import numpy as np
from PIL import Image
import torch.utils.data as data
import torchvision.transforms.functional as TF
import random
import torch 
import matplotlib.pyplot as plt
import json
import os, re
import os.path as osp
try:
    import cv2
except ImportError:
    cv2 = None
from utils.transform import build_transform 
from utils.utils import DATASET
from collections import defaultdict

HOME = osp.expanduser('~')


def _resolve_path(path_str: str) -> str:
    if not path_str:
        return os.getcwd()
    if osp.isabs(path_str) or osp.exists(path_str):
        return path_str
    cwd_path = osp.join(os.getcwd(), path_str)
    if osp.exists(cwd_path):
        return cwd_path
    home_path = osp.join(HOME, path_str)
    if osp.exists(home_path):
        return home_path
    return cwd_path


def _parse_scene_id(name) -> int:
    first = str(name).replace('\\', '/').split('/')[0]
    return int(first.split('.')[0])


def get_data(path):
    data = {}
    for root, dirs, files in os.walk(path, topdown=False):
        for name in dirs:
            data[name] = {"path": os.path.join(root, name)}
            for _, _, files in os.walk(data[name]["path"], topdown=False):
                data[name]["files"] = files
                
    return data

@DATASET.register 
class U1652_Image_D2S(data.Dataset):
    def __init__(self, data_path, transform, mode='dro', **opt):
        super().__init__()
        self.transforms = build_transform(transform)

        if 'train' in data_path.replace('\\', '/').lower(): 
            img_dir = 'drone' if mode == 'dro' else 'satellite' 
        else:
            img_dir = 'query_drone' if mode == 'dro' else 'gallery_satellite'
        
        self.mode = mode
        self.img_dir = _resolve_path(osp.join(data_path, img_dir))
        self.file_list = []
        for scene_name in sorted(os.listdir(self.img_dir)):
            scene_dir = osp.join(self.img_dir, scene_name)
            if not osp.isdir(scene_dir):
                continue
            for file in sorted(os.listdir(scene_dir)):
                file_path = osp.join(scene_name, file)
                self.file_list.append(file_path)
            
    def __getitem__(self, index):
        filename = self.file_list[index]
        file_path = osp.join(self.img_dir, filename)
        scene_name = _parse_scene_id(filename)

        img = Image.open(file_path).convert('RGB')
        img_trans = self.transforms(img)
        data = dict(x=img_trans, y=scene_name, name=filename.replace('\\', '/'), mode=self.mode)

        return data 

    def __len__(self):
        return len(self.file_list)

@DATASET.register 
class U1652_Image_S2D(data.Dataset):
    def __init__(self, data_path, transform, mode='dro', **opt):
        super().__init__()
        self.transforms = build_transform(transform)

        img_dir = 'gallery_drone' if mode == 'dro' else 'query_satellite' 
        self.mode = mode
        self.img_dir = _resolve_path(osp.join(data_path, img_dir))
        self.file_list = []
        for scene_name in sorted(os.listdir(self.img_dir)):
            scene_dir = osp.join(self.img_dir, scene_name)
            if not osp.isdir(scene_dir):
                continue
            for file in sorted(os.listdir(scene_dir)):
                file_path = osp.join(scene_name, file)
                self.file_list.append(file_path)
            
    def __getitem__(self, index):
        filename = self.file_list[index]
        file_path = osp.join(self.img_dir, filename)
        scene_name = _parse_scene_id(filename)

        img = Image.open(file_path).convert('RGB')
        img_trans = self.transforms(img).unsqueeze(0)
        data = dict(x=img_trans, y=scene_name, name=filename.replace('\\', '/'), mode=self.mode)
        return data 

    def __len__(self):
        return len(self.file_list)
    
def load_feat(data_dir, view):
    feat = torch.load(osp.join(data_dir, f'{view}_feat'), map_location='cpu', weights_only=False).to("cpu")
    gid = torch.load(osp.join(data_dir, f'{view}_id'), map_location='cpu', weights_only=False).to("cpu")
    name = torch.load(osp.join(data_dir, f'{view}_name'), map_location='cpu', weights_only=False)
    return feat, gid, name

@DATASET.register 
class Feat_Single(data.Dataset):
    def __init__(self, data_path, mode='sat', **opt):
        super().__init__()
        feat = opt['feat']
        self.feat_dir = _resolve_path(osp.join(data_path, feat) if data_path else feat)
        
        if mode == 'sat_160k': 
            img_dir = 'gallery_satellite'
            self.img_dir = _resolve_path(osp.join(data_path, img_dir) if data_path else img_dir)
            feat_160k, ids_160k, names_160k = load_feat(self.feat_dir, mode)
            feat_sat, ids_sat, names_sat = load_feat(self.feat_dir, 'sat')

            feat = torch.cat([feat_160k, feat_sat], dim=0)
            ids = torch.cat([ids_160k, ids_sat], dim=0)
            names = names_160k + names_sat
            self.mode = 'sat'

        elif mode == 'dro_split': 
            img_dir = 'query_drone'
            with open('trainOnTest.txt', 'r') as f:
                train_list = [int(x.strip()) for x in f.readlines()]
            self.img_dir = _resolve_path(osp.join(data_path, img_dir) if data_path else img_dir)
            feat, ids, names = load_feat(self.feat_dir, 'dro')
            self.mode = mode

        else: 
            img_dir = 'query_drone' if mode == 'dro' else 'gallery_satellite'
            self.img_dir = _resolve_path(osp.join(data_path, img_dir) if data_path else img_dir)
            feat, ids, names = load_feat(self.feat_dir, mode)
            self.mode = mode

        self.file_list = []
        for fea, id, name  in zip(feat, ids, names):
            id = id.item() if opt.get('remove_junk', True) else _parse_scene_id(name)
            if 'dro_split' in self.mode and id in train_list:
                continue
            self.file_list.append({'feat':fea, 'id': id, 'name':name})
            
    def __getitem__(self, index):
        file_dict = self.file_list[index]
        feat, id, name = file_dict['feat'], file_dict['id'], file_dict['name']
        if name == None:
            name = '-1'
        data = dict(x=feat, y=id, name=name, mode=self.mode)
        return data 

    def __len__(self):
        return len(self.file_list)


@DATASET.register 
class U1652_Random_drone(data.Dataset):
    def __init__(self, data_path, **opt):
        super().__init__()
        norm_dp = data_path.replace('\\', '/').rstrip('/') if data_path else ''
        if norm_dp.split('/')[-1] == 'train':
            dro_path, sat_path = 'drone', 'satellite'
        else:
            dro_path, sat_path = 'query_drone', 'gallery_satellite'
        feat = opt['feat']

        self.sat_dir = _resolve_path(osp.join(data_path, sat_path) if data_path else sat_path)
        self.dro_dir = _resolve_path(osp.join(data_path, dro_path) if data_path else dro_path)
        self.feat_dir = _resolve_path(osp.join(data_path, feat) if data_path else feat)
        self.dro_num = opt['dro_num']
        gall_feat, gid, gall_name = load_feat(self.feat_dir, 'sat')
        que_feat, qid, que_name = load_feat(self.feat_dir, 'dro')
        self.sat_list = []
        self.dro_dict = defaultdict(list)
        self.sat_id_list = []

        for fea, id, name  in zip(gall_feat, gid, gall_name):
            id = id.item() if opt.get('remove_junk', False) else _parse_scene_id(name)
            name = str(id) if name is None else name
            self.sat_list.append({'feat':fea, 'id': id, 'name':name})
            self.sat_id_list.append(id)
            
        for fea, id, name  in zip(que_feat, qid, que_name):
            id = id.item() if opt.get('remove_junk', False) else _parse_scene_id(name)
            name = str(id) if name is None else name
            self.dro_dict[id].append({'feat':fea, 'name':name})

        self.dro_id_list = list(self.dro_dict.keys())

    def sample_from_cls(self, id, num=1):
        file_list = self.dro_dict[id]
        feat_choice= np.random.choice(file_list, num)
        feat_list, name_list = [], []
        for f_dict in feat_choice:
            feat_list.append(f_dict['feat'])
            name_list.append(f_dict['name'])
        feat = torch.stack(feat_list, dim=0)
        return feat, name_list
            
    def __getitem__(self, index):
        sat_dict = self.sat_list[index]
        sat_feat, id, sat_name = sat_dict['feat'], sat_dict['id'], sat_dict['name']
        dro_id = np.random.choice(self.dro_id_list, 1)[0]

        dro_feat, dro_name = self.sample_from_cls(dro_id, self.dro_num)

        data = dict(x_s=sat_feat, x_t=dro_feat, 
                      name_s=sat_name, name_t=dro_name,
                      y_s=id, y_t=dro_id)

        return data 

    def __len__(self):
        return len(self.sat_list)