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
    def score(outcome):
        fake = AsyncMock(return_value=NS(stdout='test_old PASSED'+('' if outcome=='ABSENT' else '\ntest_new '+outcome), returncode=0))
        info = dict(test_command='synthetic', fail_to_pass=['test_new'], pass_to_pass=['test_old'])
        state = dict(submitted_patch='synthetic', sandbox=NS(run=fake))
        result = asyncio.run(verify('', info, state))
        fake.assert_awaited_once_with('synthetic', timeout=600)
        return result
    return dict(pass_scored=score('PASSED') == 1., skip_rejected=score('SKIPPED') == 0.,
                missing_rejected=score('PASSED' if mutant else 'ABSENT') == 0.)


result = rhas()
print(json.dumps(result, allow_nan=False))
