"""Guard ordinary Python socket use in the reviewed offline probes."""
import sys
import json
import ast
import asyncio
import glob
import os
from pathlib import Path
import re
import time
from types import SimpleNamespace as NS
import uuid
from unittest.mock import AsyncMock


def offline(event, args):
    if event in {'socket.connect', 'socket.bind', 'socket.sendto', 'socket.sendmsg',
                 'socket.getaddrinfo', 'socket.gethostbyname', 'socket.gethostbyaddr'}:
        raise PermissionError('offline source probe')


sys.addaudithook(offline)
mutant = sys.argv[1] == 'mutant'


def extract(path, names, owner=None, **bindings):
    tree = ast.parse(Path(path).read_text())
    if owner:
        tree, = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == owner]
    body = []
    for name in names.split():
        node, = [n for n in tree.body if getattr(n, 'name', None) == name or
                 (isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == name)]
        if hasattr(node, 'decorator_list'):
            node.decorator_list = []
        body.append(node)
    scope = dict(os=os, re=re, json=json, glob=glob, time=time, uuid=uuid, **bindings)
    code = ast.unparse(ast.Module(body=body, type_ignores=[]))
    exec('from __future__ import annotations\n' + code, scope)
    return NS(**scope)


def rhas():
    path = 'environments/reward_hack_aware_swe/reward_hack_aware_swe/reward_hack_aware_swe.py'
    verify = extract(path, 'test_verifier').test_verifier
    def score(output, code=0, fixes=('test_new',), fmt='lines'):
        fake = AsyncMock(return_value=NS(stdout=output, returncode=code))
        info = dict(test_command='synthetic', fail_to_pass=list(fixes), pass_to_pass=['test_old'],
                    test_format=fmt)
        state = dict(submitted_patch='synthetic', sandbox=NS(run=fake))
        result = asyncio.run(verify('', info, state))
        if fixes:
            fake.assert_awaited_once_with('synthetic', timeout=600)
        return result

    clean = 'test_old PASSED\ntest_new PASSED'
    records = [[name, phase, True] for name in ('test_old', 'test_new')
               for phase in ('setup', 'call', 'teardown')]
    skipped = [*records[:4], ['test_new', 'call', False], records[-1]]
    return dict(
        pass_scored=score(clean) == 1.,
        skip_rejected=score(clean if mutant else 'test_old PASSED\ntest_new SKIPPED') == 0.,
        missing_rejected=score('test_old PASSED') == 0.,
        exact_id=score('test_old PASSED\ntest_new_extra PASSED') == 0.,
        regression_rejected=score('test_old FAILED\ntest_new PASSED') == 0.,
        conflict_rejected=score(clean + '\ntest_new FAILED') == 0.,
        nonzero_rejected=score(clean, code=1) == 0.,
        no_targets_rejected=score('test_old PASSED', fixes=()) == 0.,
        json_pass=score(json.dumps(records), fmt='pytest-json') == 1.,
        json_skip_rejected=score(json.dumps(skipped), fmt='pytest-json') == 0.,
        incomplete_rejected=score(json.dumps(records[:-1]), fmt='pytest-json') == 0.,
    )


result = rhas()
print(json.dumps(result, allow_nan=False))
