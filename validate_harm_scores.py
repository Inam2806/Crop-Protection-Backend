
import json
from collections import Counter
from farmer_store import get_data, CROPS, ANIMALS


def audit() -> dict:
    data = get_data()
    farmers = {f['id'] for f in data['farmers']}
    invalid = [r['id'] for r in data['reports']
               if r['farmer_id'] not in farmers or r['animal'] not in ANIMALS or
               r['crop'] not in CROPS or r['damage_level'] not in ('none','low','medium','high')]
    return {'farmers': len(farmers), 'reports': len(data['reports']),
            'damage_levels': dict(Counter(r['damage_level'] for r in data['reports'])),
            'invalid_report_ids': invalid,
            'warning': 'Self-reported levels, not independently verified crop-loss measurements'}


if __name__ == '__main__':
    print(json.dumps(audit(), indent=2))
