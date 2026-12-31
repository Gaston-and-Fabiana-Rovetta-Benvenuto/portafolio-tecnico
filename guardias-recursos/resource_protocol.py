import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shlex
import sys
import tempfile
import time
import uuid

ROOT = Path.home() / '.local/state/devin-blackbox'
SKILL = Path.home() / '.config/devin/skills/emergencia-recursos/SKILL.md'


def write(path, value):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix=path.stem + '-', suffix='.tmp', delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def read_incident(root=ROOT):
    try:
        value = json.loads((root / 'incident.json').read_text())
        if not isinstance(value, dict) or not isinstance(value.get('active'), bool):
            raise ValueError('invalid incident')
        if value['active'] and (not isinstance(value.get('id'), str) or not value['id']
                                or not isinstance(value.get('reason'), str)):
            raise ValueError('invalid active incident')
        return value
    except FileNotFoundError:
        return {'active': False}
    except (OSError, ValueError):
        return {'active': True, 'id': 'invalid-record', 'reason': 'Registro de incidente ilegible; investigar antes de calcular'}


def publish(reason, evidence, root=ROOT):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (root / 'incident.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = read_incident(root)
        if current['active']:
            return current
        if current.get('id'):
            from monitor import Sink
            Sink(root).append(root / 'incidents.jsonl', json.dumps(current, ensure_ascii=False) + '\n', durable=True, limit=1024 * 1024)
        allowed = ('temperature_c', 'available_bytes', 'level', 'sensor', 'pid', 'oom_kill')
        current = {'active': True, 'id': uuid.uuid4().hex, 'reason': reason,
                   'utc': datetime.now(timezone.utc).isoformat(),
                   'evidence': {key: evidence[key] for key in allowed if key in evidence}}
        write(root / 'incident.json', current)
        return current


def warning(consumer, root=ROOT):
    incident = read_incident(root)
    if not incident['active']:
        return None
    if consumer not in ('devin', 'qwen'):
        raise ValueError('Consumidor desconocido')
    receipt = root / f'receipt-{consumer}.json'
    try:
        previous = json.loads(receipt.read_text())
    except (OSError, ValueError):
        previous = {}
    if previous.get('incident_id') != incident['id']:
        with (root / f'receipt-{consumer}.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            write(receipt, {'incident_id': incident['id'], 'utc': datetime.now(timezone.utc).isoformat(),
                            'meaning': 'recibido por integracion; no implica analisis por un modelo'})
    return (f"EMERGENCIA DE RECURSOS {incident['id']}: {incident['reason']}. "
            f"Detener calculos gestionados y no iniciar inferencia ni trabajos nuevos. Leer {SKILL}. "
            f"Analizar {root / 'incident.json'}, sensores, cgroups y logs. "
            'No reanudar por enfriamiento solamente; requiere causa analizada y autorizacion del usuario.')


def expect_restart(role, pid, root=ROOT, now=None):
    if role not in ('ram_guardian', 'mtm_guardian', 'renderer', 'gpu-process') or pid <= 0:
        raise ValueError('Rol o PID invalido')
    write(root / f'maintenance-{role}.json', {'pid': pid, 'expires': (time.time() if now is None else now) + 60})


def expected_restart(role, pid, root=ROOT, now=None):
    if role not in ('ram_guardian', 'mtm_guardian', 'renderer', 'gpu-process'):
        return False
    try:
        state = json.loads((root / f'maintenance-{role}.json').read_text())
        return state['pid'] == pid and (time.time() if now is None else now) < state['expires']
    except (OSError, ValueError, KeyError):
        return False


def diagnostic(command):
    if any(character in command for character in (';', '|', '&', '$', '`', '>', '<', '\n')):
        return False
    try:
        args = shlex.split(command)
    except ValueError:
        return False
    if not args:
        return False
    if args[0] in ('sensors', '/usr/bin/sensors', 'free', '/usr/bin/free', 'ps', '/usr/bin/ps', 'uptime', '/usr/bin/uptime'):
        return True
    if args[0] in ('python3', '/usr/bin/python3') and args[1:] == [str(Path(__file__).resolve()), 'status']:
        return True
    if args[0] in ('systemctl', '/usr/bin/systemctl'):
        verb = next((arg for arg in args[1:] if not arg.startswith('-')), '')
        if len(args) >= 4 and args[1:3] == ['--user', 'stop']:
            from batch_guard import managed_unit
            return all(managed_unit(unit) or unit == 'mtm.slice' for unit in args[3:])
        return verb in ('show', 'status', 'is-active', 'is-enabled', 'list-units')
    if args[0] in ('journalctl', '/usr/bin/journalctl'):
        return not any(arg.startswith(('--vacuum', '--rotate', '--flush', '--sync', '--relinquish', '--smart-relinquish')) for arg in args[1:])
    return False


def hook(event, root=ROOT):
    message = warning('devin', root)
    name = event.get('hook_event_name')
    if not message:
        session = str(event.get('session_id', ''))[:128]
        ready_path = root / 'devin-hook-ready.json'
        if name == 'PostToolUse' and session:
            try:
                previous = json.loads(ready_path.read_text())
            except (OSError, ValueError):
                previous = {}
            if previous.get('session_id') != session:
                write(ready_path, {'session_id': session, 'utc': datetime.now(timezone.utc).isoformat()})
                return {'hookSpecificOutput': {'hookEventName': name, 'additionalContext':
                        f'Canal de emergencias de recursos conectado. No hay incidente activo. Skill: {SKILL}.'}}
        return {}
    if name == 'PreToolUse':
        if event.get('tool_name') == 'exec' and not diagnostic(event.get('tool_input', {}).get('command', '')):
            return {'decision': 'block', 'reason': message}
        return {}
    if name in ('PostToolUse', 'SessionStart', 'UserPromptSubmit'):
        return {'hookSpecificOutput': {'hookEventName': name, 'additionalContext': message}}
    return {}


def resolve(incident_id, analysis, root=ROOT):
    from monitor import temperature
    from batch_guard import memory
    state = json.loads((root / 'batch/state.json').read_text())
    total, available = memory()
    temp = temperature()
    if (temp is None or temp > 70 or not total or available / total < 0.28
            or state.get('level') != 0 or time.time() - (root / 'batch/state.json').stat().st_mtime > 8):
        raise RuntimeError('No se puede cerrar: recursos o controlador no estabilizados')
    if not 20 <= len(analysis.strip()) <= 2000:
        raise ValueError('Registrar causa y mitigacion en 20-2000 caracteres antes de autorizar')
    with (root / 'incident.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        incident = read_incident(root)
        if incident.get('id') != incident_id or not incident['active']:
            raise ValueError('Incidente incorrecto o ya cerrado')
        incident.update(active=False, analysis=analysis, closed_utc=datetime.now(timezone.utc).isoformat())
        write(root / 'incident.json', incident)


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('status')
    commands.add_parser('hook')
    restart = commands.add_parser('expect-restart')
    restart.add_argument('role')
    restart.add_argument('--pid', type=int, required=True)
    close = commands.add_parser('resolve')
    close.add_argument('incident_id')
    close.add_argument('--analysis', required=True)
    args = parser.parse_args()
    if args.command == 'status':
        print(json.dumps(read_incident(), indent=2))
    elif args.command == 'hook':
        print(json.dumps(hook(json.load(sys.stdin))))
    elif args.command == 'expect-restart':
        expect_restart(args.role, args.pid)
    else:
        resolve(args.incident_id, args.analysis)
