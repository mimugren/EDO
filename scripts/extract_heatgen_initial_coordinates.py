"""Statically read author initial coordinates, without running author code."""
import ast
import hashlib
import json
import operator
import re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'data/heatgen_source_audit_20261110/repository'
OUT=ROOT/'outputs/heatgen_original_coordinates_20261110'

def number(node):
    if isinstance(node,ast.Constant) and type(node.value) in (int,float):return node.value
    if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.USub):return -number(node.operand)
    if isinstance(node,ast.BinOp):
        fn={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv}.get(type(node.op))
        if fn:return fn(number(node.left),number(node.right))
    raise ValueError('Non-numeric syntax in coordinate expression')

def main():
    py=SRC/'data__combined_shape_position_matlab_api_2_3rdcopy_constraint_modified.py'
    model=SRC/'data__pmcopy3_Final_dimen_complete_two_shape_uniform_heat_source.m'
    tree=ast.parse(py.read_text(encoding='utf-8'))
    node=next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='parameters' for t in n.targets))
    params={ast.literal_eval(k):number(v) for k,v in zip(node.keys,node.values)}
    assert len(params)==48
    points=np.array([[[params[f'x{i}{j}'],params[f'y{i}{j}']] for j in range(1,13)] for i in (1,2)])
    # Read the curve topology from the author's COMSOL statements, not a guessed ordering.
    mapping=re.findall(r'feature\("cc([12])"\)\.feature\("cb([1-4])"\)\.setIndex\("p", "([xy][0-9]+)", ([01]), ([0-3])\)',model.read_text(encoding='utf-8'))
    assert len(mapping)==64
    curves=np.full((2,4,4,2),np.nan)
    for fin,seg,key,axis,idx in mapping:curves[int(fin)-1,int(seg)-1,int(idx),int(axis)]=params[key]
    assert np.isfinite(curves).all()
    for fin in curves:
        for j in range(4):assert np.array_equal(fin[j,3],fin[(j+1)%4,0])
    t=np.linspace(0,1,251)[:,None]
    weights=np.hstack(((1-t)**3,3*(1-t)**2*t,3*(1-t)*t*t,t**3))
    outlines=np.array([np.concatenate([weights@segment for segment in fin]) for fin in curves])
    OUT.mkdir(exist_ok=True)
    np.save(OUT/'initial_control_points.npy',points)
    np.save(OUT/'initial_bezier_outline.npy',outlines)
    audit=json.loads((SRC.parent/'repository_audit.json').read_text())
    record={'status':'author_initial_geometry_not_published_optimized_result','source_repository':audit['repository'],'commit':audit['commit'],
            'source_lines':[16,33],'source_sha256':hashlib.sha256(py.read_bytes()).hexdigest(),
            'coordinate_convention':'Author source numeric coordinates, unscaled; no physical unit conversion applied.',
            'control_points':points.tolist(),'segments':curves.tolist(),
            'note':'These are the initialization parameters before CMA-ES. They are not verified as any optimized figure in the paper. No CFD has been run for this extraction.'}
    (OUT/'initial_coordinates.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    fig,ax=plt.subplots(figsize=(6,5))
    for i,outline in enumerate(outlines):
        ax.fill(outline[:,0],outline[:,1],color=('steelblue','darkorange')[i],label=f'Fin {i+1}')
    ax.set(xlim=(-.22,.36),ylim=(.18,.84),xlabel='x (author source coordinates)',ylabel='y (author source coordinates)',title='HeatGen author-provided INITIAL geometry\nExact Bezier control points; no image tracing')
    ax.set_aspect('equal');ax.grid(alpha=.2);ax.legend(loc='center right')
    fig.tight_layout();fig.savefig(OUT/'initial_geometry.png',dpi=160);plt.close(fig)
    print(json.dumps({'control_point_count':int(points.shape[0]*points.shape[1]),'closed_curves':True,'output':str(OUT)}))

if __name__=='__main__':main()
