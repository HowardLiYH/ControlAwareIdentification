"""Create an executed, self-contained derivation notebook from the checked notes."""
import contextlib,io,json,pathlib,sys
import nbformat

ROOT=pathlib.Path(__file__).resolve().parents[1]
notes=(ROOT/'research/mathematics.md').read_text()
cells=[nbformat.v4.new_markdown_cell(notes)]
code='''from pathlib import Path
import sys
root = Path.cwd()
if root.name == "research": root = root.parent
sys.path.insert(0, str(root / "src"))
import numpy as np
from cai.numerics import lqr, cost

w = np.array([10000/101, .5])
a_true = np.array([1.2, .8])
a_pred = 1.0
a_control = float(w @ a_true / w.sum())
pred = lambda a: float(np.sum((a-a_true)**2))
regret = lambda a: float(w @ ((a-a_true)**2))
print({"a_prediction": a_pred, "a_control": a_control,
       "prediction_loss_at_prediction_min": pred(a_pred),
       "regret_at_prediction_min": regret(a_pred),
       "regret_at_control_min": regret(a_control),
       "prediction_loss_at_control_min": pred(a_control)})

true = np.column_stack([np.diag(a_true), np.eye(2)])
Q = np.zeros((2,2)); Qf = np.diag([100.,1.]); R = np.eye(2)
Kstar = lqr(true,Q,R,Qf,1)[0]
Jstar = cost(true,Kstar,Q,R,Qf,np.eye(2),np.zeros((2,2)))[0]
for a in [a_pred,a_control]:
    model = np.column_stack([a*np.eye(2),np.eye(2)])
    K = lqr(model,Q,R,Qf,1)[0]
    J = cost(true,K,Q,R,Qf,np.eye(2),np.zeros((2,2)))[0]
    np.testing.assert_allclose(J-Jstar,regret(a),rtol=1e-9,atol=1e-10)
    print({"a":a,"actual_cost":J,"oracle_cost":Jstar,"regret":J-Jstar})
print("Exact scalar formulas and LQR cost agree.")
'''
stream=io.StringIO()
with contextlib.redirect_stdout(stream): exec(compile(code,'<notebook-fixture>','exec'),{})
cell=nbformat.v4.new_code_cell(code,execution_count=1,outputs=[nbformat.v4.new_output('stream',name='stdout',text=stream.getvalue())]); cells.append(cell)
cells.append(nbformat.v4.new_markdown_cell('The fixture output above was executed by scripts/make_notebook.py. Full numerical verification and every failed attempt are preserved in results/B2/logs and the resource ledger. No B3 candidate or reporting data are used.'))
nb=nbformat.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':sys.version.split()[0]}})
nbformat.validate(nb); nbformat.write(nb,ROOT/'research/mathematics.ipynb'); print(stream.getvalue())
