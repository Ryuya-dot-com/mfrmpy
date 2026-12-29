"""Finite-horizon design for correct confirmation, remaining cost and a passage constraint."""
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from scipy.special import expit

from ._ordinal_confirmation import _Level, _Rule, _backward, _compile, _law, _layers, _reserve


class _Stage(NamedTuple):
    tasks: tuple
    state: np.ndarray
    after: np.ndarray
    position: np.ndarray
    probability: np.ndarray
    null: np.ndarray
    info: np.ndarray
    choice: np.ndarray | None


def _grid(stages, sign, h, fisher):
    """All available next choices, before any price is applied to a false passage."""
    from ._review import _log_probs
    state = np.array([0])
    fixed = iter(_layers(stages, sign, h, "information")) if fisher else None
    for tasks in stages:
        # Two planning atoms of equal weight. The limiting wrong-side atom is at the cut.
        p = expit(state/32.)
        logs = np.array([_log_probs(sign*q.slope*np.array([0.,h]),
                                    np.mean(q.steps, axis=1))[:, ::sign] for q in tasks])
        base, alt = np.exp(logs).transpose(1,0,2)
        probability = (1.-p[:,None,None])*base + p[:,None,None]*alt
        null = np.array([_law(q, sign, 0., 1) for q in tasks])
        if fixed is None:
            delta = np.rint(32*np.clip(logs[:,1]-logs[:,0], -32., 32.)).astype(int)
            scores = np.clip(state[:,None,None]+delta, -1024, 1024)
            after, index = np.unique(scores, return_inverse=True)
            index = index.reshape(scores.shape)
            info = []
            for q in tasks:
                law = np.exp(_log_probs(sign*q.slope*p*h, np.mean(q.steps, axis=1)))
                k = np.arange(law.shape[1])
                info.append(q.slope**2*np.sum(law*(k-(law@k)[:,None])**2,axis=1))
            yield _Stage(tasks,state,after,index,probability,null,np.array(info).T,None)
        else:
            layer = next(fixed)
            ids = np.arange(len(state))
            after = np.unique(layer.score)
            yield _Stage(tasks,state,after,layer.index[:,None,:],
                         probability[ids,layer.choice][:,None,:],null[layer.choice][:,None,:],
                         layer.info[:,None],layer.choice)
        state = after


def _solve(grid, terminal, sign, penalty, price, completion):
    """One backward pass. Actions are hold, confirm, or administer one of the tasks."""
    def stop(states):
        return expit(states/32.) - penalty*expit(-states/32.)

    claim = stop(terminal)
    value = np.maximum(0.,claim)
    action = np.where(claim>0.,1,-1)
    risk = np.zeros_like(value)
    levels, stops = [], []
    for node in reversed(grid):
        ids = np.arange(len(node.state))
        costs = np.array([q.cost for q in node.tasks],dtype=float)
        if node.choice is not None:
            costs = costs[node.choice,None]
        future = (value[node.position]*node.probability).sum(axis=2)
        net = completion*future - price*costs
        chosen = np.argmax(net,axis=1)
        index = node.position[ids,chosen]
        tasks = chosen if node.choice is None else node.choice
        null = node.null[tasks] if node.choice is None else node.null[:,0]
        a = action[index]
        # Stop actions belong to the child. Re-evaluate *actual* probabilities,
        # allowing any stochastically smaller support law, including after routing.
        risk = _backward(np.where(a>0,1.,np.where(a<0,0.,risk[index])),null,1)
        levels.append(_Level(node.tasks,node.state,tasks,node.info[ids,chosen],index,terminal[index]))
        stops.append(a)
        terminal = node.state
        claim = stop(terminal)
        cont = net[ids,chosen]
        value = np.maximum(np.maximum(0.,claim),cont)
        action = np.where(cont>np.maximum(0.,claim),0,np.where(claim>0.,1,-1))
    # At entry we require a fresh performance. Non-allocation is considered separately.
    return float(risk[0])+1.e-12, tuple(reversed(levels)), tuple(reversed(stops))


def _trim(layers, actions):
    """Discard states unreachable under the selected rule, retaining stage numbers."""
    keep = np.array([0])
    selected, stops = [], []
    for layer, action in zip(layers,actions):
        a = action[keep]
        child = layer.index[keep]
        active = np.unique(child[a==0])
        # A stopped child's index is never used. Use a valid placeholder for vectorized evaluation.
        index = np.where(a==0,np.searchsorted(active,child),0)
        selected.append(_Level(layer.tasks,layer.state[keep],layer.choice[keep],layer.info[keep],
                               index,layer.score[keep]))
        stops.append(a)
        if not len(active):
            break
        keep = active
    return tuple(selected),tuple(stops)


def _outlook(rule,h,completion):
    """Unrounded operating values under each design atom, before each task."""
    values = []
    future = None
    for level,action in reversed(list(zip(rule.layers,rule.actions))):
        p = np.array([[_law(q,rule.sign,x) for q in level.tasks] for x in (0.,h)])[:,level.choice]
        cost = np.array([q.cost for q in level.tasks])[level.choice]
        power = 0. if future is None else future[0][:,level.index]
        bill = 0. if future is None else future[1][:,level.index]
        hit = completion*(p*np.where(action==0,power,action>0)).sum(axis=2)
        spend = cost+completion*(p*np.where(action==0,bill,0.)).sum(axis=2)
        future = hit,spend
        values.append(future)
    return tuple(reversed(values))


@lru_cache(maxsize=32)
def _design(stages, sign, h, allowance, price, completion, *, fisher_only=False):
    """Search a finite set of penalties. Never accept by price or approximate odds alone."""
    from ._review_checks import _digest
    reference = _compile(stages,sign,h,"information",allowance)
    best = None
    seen = set()

    def consider(rule,origin):
        nonlocal best
        hit,cost = _outlook(rule,h,completion)[0]
        mean = float(cost[:,0].mean())
        correct = float(hit[1,0])/2
        rank = (correct-price*mean,-mean,-rule.crossing)
        if correct>0 and (best is None or rank>best[0]):
            best = rank,rule,origin

    if reference is not None:
        consider(reference,"information")
    for fixed in ((True,) if fisher_only else (True,False)):
        grid = tuple(_grid(stages,sign,h,fixed))
        terminal = grid[-1].after
        left,right = -4.,32.
        for _ in range(19):
            mid = (left+right)/2
            risk,layers,actions = _solve(grid,terminal,sign,np.exp(mid),price,completion)
            if risk>allowance:
                left = mid
                continue
            right = mid
            if risk <= 1.e-12:
                continue
            layers,actions = _trim(layers,actions)
            code = _digest([(i,layer.choice.tolist(),layer.index.tolist(),a.tolist())
                            for i,(layer,a) in enumerate(zip(layers,actions))])
            if code not in seen:
                seen.add(code)
                rule = _Rule(sign,layers,actions,risk,_reserve(layers,actions),code)
                consider(rule,"stopping" if fixed else "joint")
    if best is None:
        return None, "unreachable", ()
    if best[0][0]<=0.:
        return None, "cost", ()
    _,rule,origin = best
    return rule,origin,_outlook(rule,h,completion)
