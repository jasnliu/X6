"""Interrupted-stroke withdrawal, separate from free-space path planning.

Only explicit Return can consume this proof. Hold never finishes a stroke.
The bounded planner child checks a monotone J7/J6 withdrawal against every
occupied cell with the original padded stick. Only initially touched connected
surfaces may remain in contact; maximum and summed penetration must decrease
for each component, and prime must pass the ordinary full collision check.
No scene voxels are deleted.
"""
import json
from pathlib import Path
import numpy as np
from drum_planner.common import digest
from drum_planner.execution import TRACK_L1
from drum_planner.baseline.paths import validate_timing, validate_drive_speed

POLICY = 'monotone_single_joint_contact_exit_v1'


def capture(app):
    """Remember actual generated strike-owner anchors before fault replacement.

    Read-only metadata: no device I/O and no authority to move on Hold.
    Retained across retry/replacement, reset by each newly loaded mission.
    """
    if not getattr(app, 'motion', None) or not getattr(app, 'curves', None):return None
    if any(abs(app.motion.progress[s]-c.duration)>1e-9 for s,c in app.curves.items()):return None
    from .hybrid_strike import HybridSession
    from .snare_beat import SnareSession
    sides={}
    for side,joint in (('right',6),('left',5)):
        worker=getattr(app.bus,f'{side}_joint{joint+1}_session',None)
        goal=app.curves[side].at(app.curves[side].duration)
        if side=='right' and isinstance(worker,HybridSession):
            anchor=worker.controller.anchor
            low,high=worker.lower,worker.upper
        elif side=='left' and isinstance(worker,SnareSession):
            anchor=-worker.template.anchor
            # Same hard excursion ceiling enforced by SnareController, not a
            # new permitted stroke or a request to strike this deeply.
            low,high=anchor,anchor+np.radians(14.)
        else:continue
        if abs(anchor-goal[joint])>TRACK_L1:continue
        sides[side]=dict(joint=joint+1,anchor=float(anchor),lower=float(low),upper=float(high))
    if not sides:return None
    return dict(policy=POLICY,mission_sha256=digest(app.mission_path),sides=sides)


def candidate_steps(curves,held,progress,context,mission_path):
    """Return None for ordinary off-path holds; never guess strike provenance."""
    if not context:return None
    if context.get('policy')!=POLICY or context.get('mission_sha256')!=digest(mission_path):
        raise ValueError('Strike recovery provenance does not match this mission')
    if any(abs(progress[s]-c.duration)>1e-9 for s,c in curves.items()):return None
    steps=[]
    for side,joint,sign in (('right',6,1.),('left',5,-1.)):
        c=curves[side];start=np.asarray(held[side],float);prime=c.at(c.duration)
        if np.sum(abs(start-prime))<=TRACK_L1:continue
        record=context['sides'].get(side)
        if record is None:return None
        if record.get('joint')!=joint+1 or not np.isfinite(record['anchor']) or abs(record['anchor']-prime[joint])>TRACK_L1:
            raise ValueError('Strike recovery anchor/joint mismatch')
        fixed=np.delete(start-prime,joint)
        if np.sum(abs(fixed))+abs(record['anchor']-prime[joint])>TRACK_L1:return None
        delta=sign*(record['anchor']-start[joint])
        if not 0.<delta<=np.radians(14.) or not record['lower']<=start[joint]<=record['upper']:
            return None
        goal=start.copy();goal[joint]=record['anchor']  # Other joints stay exactly at measured Hold.
        limits=np.minimum(c.limits,np.array([[.6]*7,[1.2]*7,[6.]*7]))*np.array([.5,.25,.125])[:,None]
        lv,la,lj=limits[:,joint]
        duration=max(.35,1.875*delta/lv,np.sqrt(5.774*delta/la),np.cbrt(60.*delta/lj))*1.001
        step=dict(kind='strike_return',side=side,start=start.tolist(),goal=goal.tolist(),duration=float(duration),
                  withdrawal_policy=POLICY,limits=limits.tolist())
        from .generated_controller import Connector
        curve=Connector(c,step,side);validate_timing(curve);validate_drive_speed(curve,1.)
        steps.append(step)
    return steps or None


def check_step(obj,step,current,folder):
    """Native independent full-body plus per-occupied-cell contact-exit check."""
    from drum_planner import planning
    from drum_planner.baseline.tasks import margin_contract
    side=step['side'];other='left' if side=='right' else 'right'
    req=json.loads((Path(obj['plans'][side]).parent/'backend_request.json').read_text())
    req.update(start=step['start'],goal=step['goal'],strike_withdrawal=POLICY)
    req[other]=np.asarray(current[other]).tolist()
    if side=='left':req['left']=step['start']
    start=np.asarray(step['start']);delta=np.asarray(step['goal'])-start
    # A monotone one-joint quintic has exactly this straight configuration-space
    # geometry. Check uniform geometry (<=1 mrad, finer than native 3 mrad
    # edges), not thousands of numerically duplicate endpoint poses from the
    # time law. Timing/drive extrema are checked independently above.
    count=max(2,int(np.ceil(np.sum(abs(delta))/.001))+1)
    samples=np.linspace(start,np.asarray(step['goal']),count)
    req['check_states']=samples.tolist()
    margins=margin_contract(req)
    result=planning.backend(req,folder,'strike_exit')
    proof=result.get('strike_exit',{})
    if (result.get('status')!='strike_exit_checked' or result.get('collision_policy')!=planning.COLLISION_POLICY
            or result.get('strict_unknown_space') is not False or not proof.get('all_valid')
            or proof.get('policy')!=POLICY or proof.get('world_cells_removed')!=0
            or not proof.get('prime_fully_checked') or result.get('world_padding')!=margins.get('world_padding')):
        raise ValueError(side+' strike withdrawal rejected; holding, not relaxing: '+str(proof or result))
    return dict(**proof,**margins,geometric_step_rad=.001,exact_single_joint_geometry=True)


def checked_return(obj,curves,held,progress,context,mission_path,folder):
    """Withdrawal first, then independently checked right/left prefix return."""
    from .generated_planning import _check_return_step
    from drum_planner.baseline.paths import recovery,recovery_samples
    steps=candidate_steps(curves,held,progress,context,mission_path)
    if steps is None:return None
    current={s:np.asarray(q,float).copy() for s,q in held.items()};proofs={}
    for step in steps:
        side=step['side']
        print('RETURN: checking interrupted '+side+' stroke withdrawal; no new strikes.',flush=True)
        proofs['withdrawal_'+side]=check_step(obj,step,current,Path(folder)/('withdrawal-'+side))
        current[side]=np.asarray(step['goal'])
    for side in ('right','left'):
        spec=recovery(curves[side],current[side],float(progress[side]),.5)
        samples=recovery_samples(curves[side],spec)
        proofs[side]=_check_return_step(obj,side,current,samples,Path(folder)/('prefix-'+side))
        steps.append(dict(kind='prefix',side=side,spec=spec,duration=spec['bridge_s']+spec['return_s']))
        current[side]=curves[side].at(0.)
    return steps,proofs
