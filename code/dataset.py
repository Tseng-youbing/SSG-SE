import os
import random
import mne
import scipy.io as io

# generate 3s normal EEG
root_dir = '/opt/data/private/EEG'
Dirs = ['raw']

save_dir_normal = '/opt/data/private/EEG/128MDDtrain/HC'
if not os.path.exists(save_dir_normal):
    os.makedirs(save_dir_normal)
total = 0
for Dir in Dirs:
    save_dir = os.path.join(save_dir_normal, Dir)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    Path = '/opt/data/private/EEG/filter44-HC.edftrain'
    for root, dirs, files in os.walk(Path):
        for file in files:
            path = os.path.join(root, file)
            raw = mne.io.read_raw_edf(path, verbose=False)
            data = raw.get_data()
            data = data[:128]
            length = data.shape[1]
            nums = int(length / 500)
            for j in range(nums):
                if (j + 1) * 500> length:
                    break
                data_ = data[:, j * 500:(j + 1) * 500]
                savepath = os.path.join(save_dir, file[:-4] + '_a{}_t{}.mat'.format(j, total))
                dict = {}
                dict['data'] = data_
                io.savemat(savepath, dict)
                total += 1

save_dir_md = '/opt/data/private/EEG/128MDDtrain/MDD'
if not os.path.exists(save_dir_md):
    os.makedirs(save_dir_md)
total = 0
for Dir in Dirs:
    save_dir = os.path.join(save_dir_md, Dir)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    Path = '/opt/data/private/EEG/filter44-MDD.edftrain'
    for root, dirs, files in os.walk(Path):
        for file in files:
            path = os.path.join(root, file)
            raw = mne.io.read_raw_edf(path, verbose=False)
            data = raw.get_data()
            data = data[:128]
            length = data.shape[1]
            nums = int(length / 500)
            for j in range(nums):
                if (j + 1) * 500> length:
                    break
                data_ = data[:, j * 500:(j + 1) * 500]
                savepath = os.path.join(save_dir, file[:-4] + '_a{}_t{}.mat'.format(j, total))
                dict = {}
                dict['data'] = data_
                io.savemat(savepath, dict)
                total += 1


# EEG path ——> txt
normal_paths = []
for root, dirs, files in os.walk('/opt/data/private/EEG/128MDDtrain/HC'):
    for file in files:
        path = os.path.join(root, file)
        normal_paths.append(path)
random.shuffle(normal_paths)

md_paths = []
for root, dirs, files in os.walk('/opt/data/private/EEG/128MDDtrain/MDD'):
    for file in files:
        path = os.path.join(root, file)
        md_paths.append(path)
random.shuffle(md_paths)




save_dir = '/opt/data/private/EEG/128MDDtrain/all_TXT_3s'
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

with open('{}/HC.txt'.format(save_dir), 'w+') as f:
    for file in normal_paths:
        f.write(file + "\n")

with open('{}/MDD.txt'.format(save_dir), 'w+') as f:
    for file in md_paths:
        f.write(file + "\n")
