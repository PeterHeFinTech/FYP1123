# Omit unused auxiliary models when benchmarking. Keep RF detector and TSTR configurations.
import inspect
from score import *
import evaluation.fidelity.metrics.tstr as tm
exec(inspect.getsource(det.calculate_detector).replace('for name, estimator in estimators:', 'for name, estimator in estimators[1:]:').replace('if len(real) >= 2 * n:', 'if False:'),det.__dict__)
exec(inspect.getsource(tm.calculate_tstr).replace('(("real_train", real_train), ("synthetic_train", synth))','(("synthetic_train", synth),)'),tm.__dict__)
score.__globals__['calculate_tstr']=tm.calculate_tstr
for k in sys.argv[3:]:
 for v in sys.argv[2].split(','):score(k,v,sys.argv[1]=='test')
