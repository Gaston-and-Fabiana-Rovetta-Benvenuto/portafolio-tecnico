import argparse
from datetime import datetime, timezone
import json
import os
import re
from pathlib import Path
import signal
import subprocess
import time

from resource_protocol import expected_restart, publish

GUARDIAN_DIR = Path('/home/director/Documentos/qwen_memory_system/mythos_cognitivo')


def unit_outcome(properties):
    if properties.get('LoadState') != 'loaded':
        return 'unknown', '?'
    return properties.get('Result', 'unknown'), properties.get('ExecMainStatus', '?')


class AgentLifecycle:
    def __init__(self):
        self.children = {}

    def add(self, child, unit, started):
        self.children[child.pid] = (child, unit, started)

    def poll(self, now):
        events = []
        for pid, (child, unit, started) in list(self.children.items()):
            status = child.poll()
            if status is None:
                continue
            del self.children[pid]
            events.append({
                'kind': 'agent_process_finished' if status == 0 else 'agent_process_failed',
                'unit': unit, 'pid': pid, 'exit_status': status,
                'duration_s': round(max(0, now - started), 3),
                'message': f'Agente PID={pid} finalizo con exit={status}; revisar su log. '
                           'El codigo de salida no certifica resultados ni decisiones.',
            })
        return events


def text(path):
    try:
        return Path(path).read_text()
    except (OSError, UnicodeError):
        return ''


def counters(value):
    return {parts[0]: int(parts[1]) for line in value.splitlines()
            if len(parts := line.split()) == 2 and parts[1].isdigit()}


def process_changes(before, after):
    return ([{'kind': 'process_disappeared', 'process': before[key]} for key in before.keys() - after.keys()]
            + [{'kind': 'process_started', 'process': after[key]} for key in after.keys() - before.keys()])


def counter_increases(before, after):
    return {key: value - before[key] for key, value in after.items()
            if key in before and value > before[key]}


def desktop_role(arguments):
    match = re.search(rb'(?:^|[\s\x00])--type=(renderer|gpu-process|utility|zygote)(?=[\s\x00]|$)', arguments)
    return match[1].decode() if match else 'main'


def temperature_band(value):
    if value is None:
        return 'UNAVAILABLE'
    return next((name for limit, name in ((85, 'KILL'), (80, 'HALF'), (75, 'REDUCE'), (70, 'ANALYZE'))
                 if value >= limit), 'NORMAL')


def cpu_percent(before, after, elapsed, ticks):
    return round(max(0, after - before) * 100 / ticks / elapsed, 1) if elapsed > 0 else None


def temperature():
    for directory in Path('/sys/class/hwmon').glob('hwmon*'):
        if text(directory / 'name').strip() != 'k10temp':
            continue
        value = text(directory / 'temp1_input').strip()
        if value.isdecimal():
            return int(value) / 1000
    return None


class GuardianLog:
    def __init__(self, path):
        self.path = path
        self.identity = None
        self.offset = 0

    def poll(self):
        try:
            with self.path.open('rb') as stream:
                stat = os.fstat(stream.fileno())
                identity = (stat.st_dev, stat.st_ino)
                if self.identity is None:
                    self.identity, self.offset = identity, stat.st_size
                    return []
                if identity != self.identity or stat.st_size < self.offset:
                    self.offset = max(0, stat.st_size - 65536)
                self.identity = identity
                stream.seek(self.offset)
                data = stream.read(65536)
                end = data.rfind(b'\n') + 1
                if not end:
                    if len(data) == 65536:
                        self.offset += len(data)
                        return [{'kind': 'guardian_log_parse_error'}]
                    return []
                self.offset += end
                events = []
                for line in data[:end].splitlines():
                    try:
                        row = json.loads(line)
                        events.append({'kind': 'guardian_alert', 'level': str(row.get('level', 'UNKNOWN'))[:20],
                                       'message': str(row.get('message', ''))[:300], 'temp': row.get('temp'),
                                       'source_local_time': str(row.get('timestamp', ''))[:40]})
                    except (ValueError, AttributeError):
                        events.append({'kind': 'guardian_log_parse_error'})
                return events
        except OSError as exc:
            return [{'kind': 'guardian_log_unavailable', 'error': type(exc).__name__}]


def notify(title, message, expire_ms=15000):
    try:
        result = subprocess.run([
            '/usr/bin/gdbus', 'call', '--session', '--dest', 'org.freedesktop.Notifications',
            '--object-path', '/org/freedesktop/Notifications', '--method',
            'org.freedesktop.Notifications.Notify', 'Devin Blackbox', '0', '',
            json.dumps(title), json.dumps(message), '[]', "{'urgency': <byte 1>}", str(expire_ms),
        ], capture_output=True, text=True, timeout=3)
        return {'ok': result.returncode == 0, 'returncode': result.returncode}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {'ok': False, 'error': type(exc).__name__}


def observed_state(path, fields):
    try:
        state = json.loads(path.read_text())
        summary = {key: state.get(key) for key in fields}
        summary['age_seconds'] = round(max(0, time.time() - path.stat().st_mtime), 1)
        return summary
    except (OSError, ValueError, AttributeError):
        return {'unavailable': True}


def sample():
    processes = {}
    uid = os.getuid()
    cgroup_paths = {Path('/sys/fs/cgroup'), Path(f'/sys/fs/cgroup/user.slice/user-{uid}.slice'),
                    Path(f'/sys/fs/cgroup/user.slice/user-{uid}.slice/user@{uid}.service/mtm.slice')}
    for proc in Path('/proc').iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            if proc.stat().st_uid != uid:
                continue
            comm = (proc / 'comm').read_text().strip()
            role = comm
            if comm.startswith('python'):
                args = (proc / 'cmdline').read_bytes().split(b'\0')
                names = {Path(os.fsdecode(arg)).name for arg in args[:4] if arg}
                if 'mtf.ram_guardian' in names:
                    role = 'ram_guardian'
                elif 'batch_guard.py' in names and b'run' in args[1:4]:
                    role = 'mtm_guardian'
                elif names & {'screen.py', 'eval.py'}:
                    role = 'kaggle_worker'
                else:
                    continue
            elif comm not in ('devin-desktop', 'devin', 'language_server'):
                continue
            if comm == 'devin-desktop':
                args = (proc / 'cmdline').read_bytes().split(b'\0')
                role = desktop_role(b' '.join(args))
            stat = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
            start = stat[19]
            cg = next((line.split(':', 2)[2] for line in (proc / 'cgroup').read_text().splitlines()
                       if line.startswith('0::')), '/')
            cpath = Path('/sys/fs/cgroup') / cg.lstrip('/')
            if not cpath.is_relative_to('/sys/fs/cgroup') or '..' in cpath.parts:
                continue
            while cpath != Path('/sys/fs'):
                cgroup_paths.add(cpath)
                cpath = cpath.parent
            processes[f'{proc.name}:{start}'] = {
                'pid': int(proc.name), 'ppid': int(stat[1]), 'comm': comm,
                'role': role, 'start_ticks': int(start), 'state': stat[0],
                'cpu_ticks': int(stat[11]) + int(stat[12]),
                'rss_bytes': int(stat[21]) * os.sysconf('SC_PAGE_SIZE'),
                'cgroup': cg,
            }
        except (OSError, ValueError, IndexError, StopIteration):
            continue
    groups = {}
    for path in sorted(cgroup_paths):
        values = {name: value.strip() for name in (
            'memory.current', 'memory.peak', 'memory.max', 'memory.swap.current', 'memory.pressure',
            'cpu.stat', 'cpu.max')
            if (value := text(path / name))}
        values['events'] = counters(text(path / 'memory.events'))
        if values['events'] or len(values) > 1:
            groups[str(path.relative_to('/sys/fs/cgroup'))] = values
    memory = counters(text('/proc/meminfo').replace(' kB', ''))
    guardian = observed_state(GUARDIAN_DIR / 'guardian_state.json', ('status', 'cpu_temp', 'timestamp', 'policy_version'))
    state_directory = Path.home() / '.local/state/devin-blackbox'
    guardian_ram = observed_state(state_directory / 'ram-guardian-state.json', ('policy_version', 'free_pct', 'action'))
    guardian_batch = observed_state(state_directory / 'batch/state.json', ('policy_version', 'level', 'cpu_quota_percent', 'units'))
    return {
        'kind': 'sample', 'processes': processes, 'cgroups': groups,
        'memory_kib': {key.rstrip(':'): value for key, value in memory.items()
                       if key.rstrip(':') in ('MemTotal', 'MemAvailable', 'SwapTotal', 'SwapFree')},
        'sample_monotonic': time.monotonic(),
        'cpu_temperature_c': temperature(),
        'guardian': guardian,
        'guardian_ram': guardian_ram,
        'guardian_batch': guardian_batch,
        'cpu_stat': text('/proc/stat').splitlines()[0].split()[1:] if text('/proc/stat') else [],
        'pressure': text('/proc/pressure/memory').strip(),
        'loadavg': text('/proc/loadavg').split()[:3],
    }


class Sink:
    def __init__(self, directory, limit=8 * 1024 * 1024, backups=3):
        self.directory = directory
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = directory / 'samples.jsonl'
        self.limit = limit
        self.backups = backups

    def append(self, path, data, durable=False, limit=None):
        limit = self.limit if limit is None else limit
        if path.exists() and path.stat().st_size + len(data.encode()) > limit:
            for index in range(self.backups, 0, -1):
                source = path if index == 1 else Path(f'{path}.{index - 1}')
                if source.exists():
                    source.replace(Path(f'{path}.{index}'))
        with path.open('a') as stream:
            stream.write(data)
            if durable:
                stream.flush()
                os.fsync(stream.fileno())

    def record(self, record, event=False):
        record = dict(record, utc=datetime.now(timezone.utc).isoformat(), monotonic=time.monotonic())
        data = json.dumps(record, separators=(',', ':')) + '\n'
        self.append(self.path, data, durable=event)
        if event:
            self.append(self.directory / 'events.jsonl', data, durable=True, limit=1024 * 1024)
            target = self.directory / 'last-event.tmp'
            with target.open('w') as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            target.replace(self.directory / 'last-event.json')


def run(directory, interval):
    os.umask(0o077)
    sink = Sink(directory)
    running = True

    def stop(signum, frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    sink.record({'kind': 'monitor_started', 'pid': os.getpid(), 'signal_sender_capture': False,
                 'boot_id': text('/proc/sys/kernel/random/boot_id').strip()}, event=True)
    previous = None
    guardian_log = GuardianLog(GUARDIAN_DIR / 'guardian_alerts.log')
    conditions = {}
    notified = {}
    jobs_seen = {}
    agent_lifecycle = AgentLifecycle()

    def unit_names(state):
        names = set()
        for u in state.get('units') or []:
            names.add(u if isinstance(u, str) else str(u.get('name', u)))
        return names

    def job_result(unit):
        try:
            saved = json.loads((Path.home() / '.local/state/devin-blackbox/job-results'
                                / f'{unit}.json').read_text())
            boot_id = text('/proc/sys/kernel/random/boot_id').strip()
            if saved.get('unit') == unit and saved.get('boot_id') == boot_id:
                return saved.get('result', 'unknown'), saved.get('exit_status', '?')
        except (OSError, ValueError, AttributeError):
            pass
        try:
            out = subprocess.run(
                ['systemctl', '--user', 'show', unit, '-p',
                 'LoadState,ActiveState,SubState,Result,ExecMainStatus'],
                capture_output=True, text=True, timeout=5).stdout
            props = dict(l.split('=', 1) for l in out.splitlines() if '=' in l)
            return unit_outcome(props)
        except (OSError, subprocess.TimeoutExpired):
            return 'unknown', '?'

    AGENT_MAX_PER_DAY = 20

    def fire_devin_agent(event):
        """Despierta un Devin headless para continuar la cadena de trabajo.
        Kill-switch: ~/.local/state/devin-blackbox/no-agent existe => no dispara.
        """
        state_dir = Path.home() / '.local/state/devin-blackbox'
        if (state_dir / 'no-agent').exists():
            sink.record({'kind': 'agent_skipped', 'reason': 'no-agent flag'}, event=True)
            return
        today = time.strftime('%Y%m%d')
        counter_file = state_dir / f'agent_count_{today}'
        count = int(counter_file.read_text().strip() or 0) if counter_file.exists() else 0
        if count >= AGENT_MAX_PER_DAY:
            sink.record({'kind': 'agent_skipped', 'reason': 'daily cap', 'count': count}, event=True)
            return
        from agent_receipts import enqueue_completion
        try:
            request_id = enqueue_completion(state_dir, event)
            counter_file.write_text(str(count + 1))
            sink.record({'kind': 'agent_queued', 'unit': event['unit'], 'count': count + 1,
                         'request_id': request_id}, event=True)
        except (OSError, ValueError) as exc:
            sink.record({'kind': 'agent_fire_failed', 'error': str(exc)}, event=True)

    def alert(event, key):
        sink.record(event, event=True)
        now = time.monotonic()
        if now - notified.get(key, -1000) >= 60:
            notified[key] = now
            expire = 60000 if event.get('kind') in ('job_finished', 'job_started') else 15000
            result = notify('Auditoria Devin', str(event.get('message', event['kind'])), expire_ms=expire)
            sink.record({'kind': 'notification_delivery', 'subject': key, **result}, event=True)

    while running:
        for event in agent_lifecycle.poll(time.monotonic()):
            alert(event, f"agent:{event['pid']}")
        current = sample()
        band = temperature_band(current['cpu_temperature_c'])
        mem = current['memory_kib']
        ram_low = mem.get('MemAvailable', 0) < mem.get('MemTotal', 0) * 0.24
        disk_worst = None
        disk_low = False
        for mp in ('/', '/mnt/nvme-data', '/mnt/LinuxData', '/mnt/sda2', '/mnt/sdc1', '/mnt/backups'):
            try:
                st = os.statvfs(mp)
            except OSError:
                continue
            pct = 1.0 - (st.f_bavail * st.f_frsize) / (st.f_blocks * st.f_frsize)
            if pct >= 0.95:
                disk_low = True
            if disk_worst is None or pct > disk_worst[1]:
                disk_worst = (mp, pct)
        disk_pct = disk_worst[1] if disk_worst else 0.0
        if band in ('HALF', 'KILL', 'UNAVAILABLE') or mem.get('MemAvailable', 0) < mem.get('MemTotal', 0) * 0.20 or disk_pct >= 0.98:
            publish('Sensor termico o RAM en nivel de emergencia' if disk_pct < 0.98 else f"Disco {disk_worst[0]} en nivel de emergencia",
                    {'temperature_c': current['cpu_temperature_c'], 'disk_pct': disk_pct, 'mount': disk_worst[0]})
        guardian_stale = current['guardian'].get('unavailable', False) or current['guardian'].get('age_seconds', 99) > 35
        for key, value, active, message in (
            ('thermal', band, band != 'NORMAL', f"CPU {current['cpu_temperature_c']} C; nivel {band}. Consultar estado del controlador MTM."),
            ('ram', ram_low, ram_low, 'RAM disponible por debajo de 24%.'),
            ('disk', disk_low, disk_low, f'Disco {disk_worst[0]} al {disk_pct*100:.1f}% — liberar espacio antes del 98% (incidente).'),
            ('guardian_stale', guardian_stale, guardian_stale, 'Estado del guardia termico ausente o sin actualizar hace mas de 35s.'),
        ):
            if conditions.get(key) != value:
                conditions[key] = value
                event = {'kind': 'sensor_transition', 'sensor': key, 'value': value, 'message': message}
                if active:
                    alert(event, f'{key}:{value}')
                else:
                    sink.record(event, event=True)
        # Tracking de unidades mtm-job: hora de lanzamiento y fin con resultado.
        units_now = unit_names(current['guardian_batch'])
        now_wall = time.time()
        for u in units_now - set(jobs_seen):
            jobs_seen[u] = now_wall
            event = {'kind': 'job_started', 'unit': u,
                     'message': f"Job {u} lanzado a las {datetime.now().strftime('%H:%M:%S')}."}
            sink.record(event, event=True)
        for u in set(jobs_seen) - units_now:
            launched = jobs_seen.pop(u)
            result, status = job_result(u)
            dur = int(now_wall - launched)
            ok = result in ('success', 'done') and status == '0'
            label = 'SIN RESULTADO CONFIRMADO' if result in ('unknown', '?') else ('TERMINO OK' if ok else 'FALLO/TRUNCO')
            event = {'kind': 'job_finished', 'unit': u, 'result': result, 'exit_status': status,
                     'duration_s': dur, 'launched_at': launched,
                     'message': (f"Job {u} {label} "
                                 f"({result}, exit={status}) tras {dur//3600}h{(dur%3600)//60:02d}m. "
                                 f"Lanzado a las {datetime.fromtimestamp(launched).strftime('%H:%M:%S')}.")}
            alert(event, 'job:' + u)
            fire_devin_agent(event)
        for event in guardian_log.poll():
            if event.get('level') in ('ANALYZE', 'REDUCE', 'HALF', 'KILL'):
                alert(event, 'guardian:' + event['level'])
            else:
                sink.record(event, event=True)
        if previous is not None:
            elapsed = current['sample_monotonic'] - previous['sample_monotonic']
            for key, process in current['processes'].items():
                old = previous['processes'].get(key)
                if old is not None:
                    process['cpu_percent_one_core'] = cpu_percent(old['cpu_ticks'], process['cpu_ticks'], elapsed, os.sysconf('SC_CLK_TCK'))
            for event in process_changes(previous['processes'], current['processes']):
                if event['kind'] == 'process_disappeared' and event['process']['role'] in ('renderer', 'gpu-process', 'ram_guardian', 'mtm_guardian'):
                    role, pid = event['process']['role'], event['process']['pid']
                    if expected_restart(role, pid):
                        event['kind'] = 'expected_restart'
                        sink.record(event, event=True)
                        continue
                    if role in ('ram_guardian', 'mtm_guardian'):
                        replacement = [p for p in current['processes'].values()
                                       if p['role'] == role and p['pid'] != pid]
                        heartbeat = current['guardian_ram' if role == 'ram_guardian' else 'guardian_batch']
                        heartbeat_fresh = not heartbeat.get('unavailable', True) and heartbeat.get('age_seconds', 999) <= 15
                        if replacement or heartbeat_fresh:
                            event['kind'] = 'guardian_replaced'
                            event['message'] = (f"{role} PID={pid} desaparecio pero el guardia sigue vivo"
                                                f" (nuevo PID={replacement[0]['pid'] if replacement else 'desconocido'}).")
                            sink.record(event, event=True)
                            continue
                        publish('Desaparicion inesperada de guardia vigilado', {'sensor': role, 'pid': pid})
                        event['message'] = f"Desaparecio {role} PID={pid}; causa aun desconocida."
                        alert(event, role)
                    else:
                        replacement = [p for p in current['processes'].values()
                                       if p['role'] == role]
                        event['kind'] = 'renderer_replaced' if replacement else event['kind']
                        event['message'] = (f"{role} PID={pid} reciclado por PID={replacement[0]['pid']}."
                                            if replacement else
                                            f"Desaparecio {role} PID={pid} sin reemplazo; se registra para forense, sin cartel.")
                        sink.record(event, event=True)
                else:
                    sink.record(event, event=True)
            for group, values in current['cgroups'].items():
                old = previous['cgroups'].get(group)
                if old is not None and (delta := counter_increases(old['events'], values['events'])):
                    event = {'kind': 'cgroup_counter_increased', 'cgroup': group, 'delta': delta,
                             'message': f'Cgroup {group}: {delta}'}
                    if delta.get('oom_kill', 0) or delta.get('oom', 0):
                        publish('Nuevo evento OOM en cgroup vigilado', {'sensor': group, 'oom_kill': delta.get('oom_kill', 0)})
                        alert(event, 'oom:' + group)
                    else:
                        sink.record(event, event=True)
        sink.record(current)
        previous = current
        time.sleep(interval)
    sink.record({'kind': 'monitor_stopped'}, event=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', type=Path, default=Path.home() / '.local/state/devin-blackbox')
    parser.add_argument('--interval', type=float, default=2)
    parser.add_argument('--test-notification', action='store_true')
    args = parser.parse_args()
    if args.interval < 1:
        parser.error('--interval debe ser >= 1')
    if args.test_notification:
        os.umask(0o077)
        result = notify('Prueba de caja negra', 'PRUEBA: canal de alertas activo. No hay sobrecarga ni crash provocado.')
        Sink(args.directory).record({'kind': 'notification_self_test', **result}, event=True)
        print(json.dumps(result))
        raise SystemExit(0 if result['ok'] else 1)
    run(args.directory, args.interval)
