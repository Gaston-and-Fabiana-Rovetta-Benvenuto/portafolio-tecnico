import argparse
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parent))
from monitor import GUARDIAN_DIR, Sink, counters, notify, temperature, text
from resource_protocol import publish, read_incident

STATE_DIR = Path.home() / '.local/state/devin-blackbox/batch'
MEMORY_MAX = 4 * 1024 ** 3
QUOTAS = (200, 100, 50, 25)
# Trabajos que exceden 4 GiB van a verify.slice (misma cuota termica,
# mismo prefijo de unidad para que el guardian los detenga igual).
VERIFY_SLICE_MIN = MEMORY_MAX + 1


def parse_mem(text_value):
    """'4G'|'16G'|'512M' -> bytes."""
    m = re.fullmatch(r'(\d+)([GM])', text_value.strip().upper())
    if not m:
        raise ValueError('Formato de memoria invalido (ej: 4G, 16G, 512M)')
    return int(m.group(1)) * (1024 ** (3 if m.group(2) == 'G' else 2))


def slice_for(mem_bytes):
    return 'verify.slice' if mem_bytes > MEMORY_MAX else 'mtm.slice'


def managed_unit(name):
    return re.fullmatch(r'mtm-job-[a-z0-9][a-z0-9-]*\.service', name) is not None


class Policy:
    def __init__(self):
        self.level = 0
        self.cool_since = None

    def update(self, temp, available_ratio, now):
        if (temp is None or not math.isfinite(temp) or temp < 0
                or available_ratio is None or not math.isfinite(available_ratio)
                or available_ratio < 0.20 or temp >= 85):
            target = 3
        elif temp >= 80:
            target = 2
        elif temp >= 75 or available_ratio < 0.24:
            target = 1
        else:
            target = 0
        if target >= self.level:
            self.level, self.cool_since = target, None
        elif temp <= 70 and available_ratio >= 0.28:
            if self.cool_since is None:
                self.cool_since = now
            if now - self.cool_since >= 30:
                self.level, self.cool_since = target, None
        else:
            self.cool_since = None
        return self.level


def systemctl(*args):
    result = subprocess.run(['/usr/bin/systemctl', '--user', *args],
                            capture_output=True, text=True, timeout=10)
    if result.returncode:
        raise RuntimeError(f'systemctl fallo ({result.returncode}): {result.stderr.strip()[:200]}')
    return result.stdout.strip()


def active_units():
    rows = json.loads(systemctl('list-units', '--type=service', '--all', '--output=json', '--no-pager', 'mtm-job-*.service'))
    return [row['unit'] for row in rows if managed_unit(row['unit']) and row['active'] in ('active', 'activating', 'deactivating')]


def stop_units(units):
    owned = [unit for unit in units if managed_unit(unit)]
    if owned:
        systemctl('--no-block', 'stop', *owned)


def write_state(path, data):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as stream:
        json.dump(data, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def heartbeat():
    address = os.environ.get('NOTIFY_SOCKET')
    if address:
        if address.startswith('@'):
            address = '\0' + address[1:]
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as client:
            client.sendto(b'READY=1\nWATCHDOG=1', address)


def memory():
    info = counters(text('/proc/meminfo').replace(' kB', ''))
    total, available = info.get('MemTotal:', 0) * 1024, info.get('MemAvailable:', 0) * 1024
    return total, available


def root_policy_ready(state, age):
    return state.get('policy_version') == 'managed-batch-v1' and 0 <= age <= 35


def generation_matches(state, expected):
    return bool(expected) and state.get('controller_epoch') == expected


def launch_command(unit, command, cwd, cpus, generation='test', mem_bytes=MEMORY_MAX):
    if not managed_unit(unit) or not cpus:
        raise ValueError('Unidad o afinidad invalida')
    swap = '2G' if mem_bytes > MEMORY_MAX else '1G'
    return [
        '/usr/bin/systemd-run', '--user', '--collect', f'--unit={unit}', f'--slice={slice_for(mem_bytes)}',
        '--property=BindsTo=mtm-guard.service', '--property=After=mtm-guard.service',
        '--property=KillMode=control-group', '--property=TimeoutStopSec=10s',
        '--property=OOMPolicy=kill', '--property=Nice=10',
        f'--property=ExecStopPost=/usr/bin/python3 {Path(__file__).with_name("job_exit.py")} {unit}',
        '--property=CPUQuota=200%', f'--property=MemoryMax={mem_bytes}', f'--property=MemorySwapMax={swap}',
        f'--working-directory={cwd}', '--setenv=OPENBLAS_NUM_THREADS=1',
        '--setenv=OMP_NUM_THREADS=1', '--setenv=MKL_NUM_THREADS=1',
        '--setenv=UNCOMPUTE_KERNEL=1', '--setenv=UNCOMPUTE_EVAL_RAM_MB=2048',
        '--', '/usr/bin/python3', str(Path(__file__).resolve()), 'execute', '--generation', generation,
        '--', '/usr/bin/taskset', '--cpu-list', ','.join(map(str, cpus)), *command,
    ]


def launch(command, cwd, mem_bytes=MEMORY_MAX):
    if command and command[0] == '--':
        command = command[1:]
    if not command or not Path(command[0]).is_absolute() or not os.access(command[0], os.X_OK):
        raise ValueError('Especificar un ejecutable absoluto despues de --')
    if read_incident()['active']:
        raise RuntimeError('Incidente de recursos pendiente: analizar y autorizar antes de reanudar MTM')
    root_state_path = GUARDIAN_DIR / 'guardian_state.json'
    root_state = json.loads(root_state_path.read_text())
    if not root_policy_ready(root_state, time.time() - root_state_path.stat().st_mtime):
        raise RuntimeError('Falta activar la politica termica corregida en guardian.service')
    guard_state_path = STATE_DIR / 'state.json'
    state = json.loads(guard_state_path.read_text())
    if (time.time() - guard_state_path.stat().st_mtime > 8 or state['level'] != 0
            or state['boot_id'] != text('/proc/sys/kernel/random/boot_id').strip()):
        raise RuntimeError('Controlador MTM no listo, desactualizado o enfriando')
    systemctl('is-active', '--quiet', 'mtm-guard.service')
    if active_units():
        raise RuntimeError('Ya hay un trabajo MTM; esperar o continuar su checkpoint')
    total, available = memory()
    temp = temperature()
    if temp is None or temp >= 70 or available < total * 0.20 + mem_bytes:
        raise RuntimeError('Admision rechazada: requiere CPU <70 C y RAM para la memoria pedida mas reserva del 20%')
    cpus = sorted(os.sched_getaffinity(0))[:2]
    unit = f'mtm-job-{uuid.uuid4().hex[:12]}.service'
    subprocess.run(launch_command(unit, command, cwd.resolve(strict=True), cpus, state['controller_epoch'], mem_bytes), check=True)
    print(f'Unidad: {unit}\nLogs: journalctl --user -u {unit} -f')


def execute(command, generation):
    if command and command[0] == '--':
        command = command[1:]
    state_path = STATE_DIR / 'state.json'
    state = json.loads(state_path.read_text())
    if (read_incident()['active'] or not generation_matches(state, generation) or state.get('level', 3) == 3
            or time.time() - state_path.stat().st_mtime > 8):
        raise RuntimeError('El controlador cambio o no esta listo; reanudar explicitamente desde checkpoint')
    own_cgroup = text('/proc/self/cgroup')
    if not re.search(r'/(?:mtm|verify)\.slice/mtm-job-[a-z0-9-]+\.service(?:/|\n|$)', own_cgroup):
        raise RuntimeError('El trabajo no esta aislado en mtm.slice ni verify.slice')
    if not command or not Path(command[0]).is_absolute():
        raise ValueError('Ejecutable absoluto requerido')
    os.execv(command[0], command)


def run():
    STATE_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (STATE_DIR / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _run()


def _run():
    sink = Sink(STATE_DIR)
    policy = Policy()
    running = True
    last_level = None
    last_quota = None
    boot_id = text('/proc/sys/kernel/random/boot_id').strip()
    controller_epoch = uuid.uuid4().hex

    def stop(signum, frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        while running:
            total, available = memory()
            temp = temperature()
            level = policy.update(temp, available / total if total else None, time.monotonic())
            units = active_units()
            if level >= 2:
                publish('Temperatura, RAM o sensores requieren detencion y analisis',
                        {'temperature_c': temp, 'available_bytes': available, 'level': level})
            incident_active = read_incident()['active']
            quota = QUOTAS[3 if incident_active else level]
            if quota != last_quota:
                for managed_slice in ('mtm.slice', 'verify.slice'):
                    try:
                        systemctl('set-property', '--runtime', managed_slice, f'CPUQuota={quota}%')
                    except RuntimeError:
                        pass  # slice inexistente o inactivo
                last_quota = quota
            if level == 3 or incident_active:
                stop_units(units)
                systemctl('--no-block', 'stop', 'qwen-thinking-gpu.service')
            state = {'policy_version': 'managed-batch-v1', 'boot_id': boot_id, 'controller_epoch': controller_epoch,
                     'utc': datetime.now(timezone.utc).isoformat(), 'level': level,
                     'temperature_c': temp, 'available_bytes': available,
                     'cpu_quota_percent': quota, 'units': units, 'incident_active': incident_active}
            write_state(STATE_DIR / 'state.json', state)
            heartbeat()
            if level != last_level:
                sink.record({'kind': 'batch_policy_transition', **state}, event=True)
                if level:
                    result = notify('Proteccion MTM', f'Nivel {level}; CPU {temp} C; cuota {quota}%. Detencion de trabajos: {level == 3}.')
                    sink.record({'kind': 'notification_delivery', **result}, event=True)
                last_level = level
            time.sleep(2)
    finally:
        stop_units(active_units())
        write_state(STATE_DIR / 'state.json', {'level': 3, 'boot_id': boot_id, 'stopped': True})


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('run')
    launcher = actions.add_parser('launch')
    launcher.add_argument('--cwd', type=Path, default=Path.cwd())
    launcher.add_argument('--mem', default='4G',
                          help='MemoryMax del trabajo (ej: 4G, 16G); >4G usa verify.slice')
    launcher.add_argument('command', nargs=argparse.REMAINDER)
    executor = actions.add_parser('execute')
    executor.add_argument('--generation', required=True)
    executor.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    try:
        if args.action == 'run':
            run()
        elif args.action == 'execute':
            execute(args.command, args.generation)
        else:
            STATE_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
            with (STATE_DIR / 'launch.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                launch(args.command, args.cwd, parse_mem(args.mem))
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1)
