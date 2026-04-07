import numpy as np

kaist_numpy = np.load('./data/cache/kaist_train_data.npy', encoding="latin1", allow_pickle=True)

train_data = kaist_numpy.tolist()

true_label = 0
false_label = 0
for label in train_data:
    if len(label['bboxes']) == 0:
        false_label += 1
    else:
        true_label += 1

pass

# 'data/kaist/kaist_train/set02/V000/visible/I01493.jpg'
# 'data/kaist/kaist_train/set02/V000/lwir/I01493.jpg'
# 'data/kaist/kaist_train/set05/V000/visible/I02459.png'
# 'data/kaist/kaist_train/set05/V000/lwir/I02459.png'
