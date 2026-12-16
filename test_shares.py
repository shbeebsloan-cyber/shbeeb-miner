"""Verify pool accounting independently of the network and GPU."""
import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import HTTPError
import gpu_miner as miner


class Shares(unittest.TestCase):
    def test_replies_before_first_speed_sample(self):
        args = SimpleNamespace(pool='http://localhost', mode='public', address='test',
                               worker='device', blocks=1, batch=4, report_every=60,
                               stats_file='-', gpu=0)
        work = dict(prefix='00'*76, share_target='0003'+'f'*60, job='a', height=12)
        device = Mock()
        device.search.side_effect = lambda p, start, *_: p + start.to_bytes(4, 'little')
        replies = [work, {'ok': True}, {'error': 'invalid'}, {'error': 'Stale job'},
                   dict(work, job='b'), {'ok': True, 'block': 'abcd'}]
        with patch.object(miner, 'pool_post', side_effect=replies) as post, \
             patch.object(miner, 'gpu_bus_id', return_value=None), \
             patch('sys.stdout', new_callable=io.StringIO) as out:
            miner.pool_loop(args, device, 'test')
        stats = [json.loads(line[6:]) for line in out.getvalue().splitlines()
                 if line.startswith('STATS ')]
        self.assertEqual([(s['shares'], s['rejected'], s['blocks']) for s in stats],
                         [(1,0,0), (1,1,0), (1,2,0), (2,2,1)])
        self.assertTrue(all(s['guesses_per_share']==16384 for s in stats))
        self.assertEqual(post.call_args.args[1], {'job':'b', 'nonce':0})

    def test_submission_error_is_a_reply(self):
        url = 'http://localhost/api/submit'
        err = HTTPError(url, 400, 'bad request', {}, io.BytesIO(b'{"error":"stale"}'))
        with patch('urllib.request.urlopen', side_effect=err):
            self.assertEqual(miner.pool_post(url, {}), {'error':'stale'})


if __name__ == '__main__':
    unittest.main()
