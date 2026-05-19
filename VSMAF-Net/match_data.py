import os
import numpy as np

SP_TAMPER = '/rootVSMA/datasets/sp/tamper'
SP_GT = '/root/VSMA/datasets/sp/gt'
SAVE_PATH = '/root/VSMA/flist/sp_only_matched.npy'

tampers = sorted(os.listdir(SP_TAMPER))
gts = sorted(os.listdir(SP_GT))

matched = []
for t in tampers:
    core_name = t.split('.')[0]
    for g in gts:
        if core_name in g:
            matched.append([os.path.join(SP_TAMPER, t), os.path.join(SP_GT, g)])
            break
np.save(SAVE_PATH, np.array(matched, dtype=object))