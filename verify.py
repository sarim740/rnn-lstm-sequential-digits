"""Verify the saved checkpoints and the sample ordering without retraining."""
from train import X,y,train,val,test,run
import numpy as np
import json
with open('results.json') as f:
    data=json.load(f)
assert len(set(train)|set(test)|set(val))==len(X)==len(train)+len(val)+len(test)
np.testing.assert_array_equal(data['indices'],test)
np.testing.assert_array_equal(data['samples'],X[test]*16)
np.testing.assert_array_equal(data['labels'],y[test])
for name in ['RNN','LSTM']:
    model=data[name]
    pred=run(list(map(np.array,model['weights'])),X[test]).argmax(1)
    np.testing.assert_array_equal(pred,model['predictions'])
    assert sum(pred==y[test])==model['stats']['correct']
    assert np.argmin([r['val_loss'] for r in model['history']])+1==model['stats']['epoch']
    print(name,'verified',sum(pred==y[test]),'of',len(test))
