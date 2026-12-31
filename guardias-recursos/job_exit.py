from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys


def persist_exit(state, unit, environment, boot_id):
    if not re.fullmatch(r'mtm-job-[a-z0-9-]+\.service', unit):
        raise ValueError('Unidad invalida')
    data = {'unit': unit, 'boot_id': boot_id,
            'utc': datetime.now(timezone.utc).isoformat(),
            'result': environment.get('SERVICE_RESULT', 'unknown'),
            'exit_code': environment.get('EXIT_CODE', 'unknown'),
            'exit_status': environment.get('EXIT_STATUS', '?')}
    if not re.fullmatch(r'-?\d{1,5}', data['exit_status']):
        data['exit_status'] = '?'
    directory = state / 'job-results'
    directory.mkdir(mode=0o700, exist_ok=True)
    temporary = directory / f'{unit}.tmp'
    temporary.write_text(json.dumps(data))
    temporary.replace(directory / f'{unit}.json')
    return data


if __name__ == '__main__':
    os.umask(0o077)
    persist_exit(Path.home() / '.local/state/devin-blackbox', sys.argv[1], os.environ,
                 Path('/proc/sys/kernel/random/boot_id').read_text().strip())
