'''
Build trainining/testing datasets
'''
import os
import json

from torchvision import datasets, transforms
from torchvision.datasets.folder import ImageFolder, default_loader
import torch

from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.data import create_transform

try:
    from timm.data import TimmDatasetTar
except ImportError:
    # for higher version of timm
    from timm.data import ImageDataset as TimmDatasetTar


def _find_file_upwards(root, filename, max_depth=6):
    current = os.path.abspath(root)
    for _ in range(max_depth):
        candidate = os.path.join(current, filename)
        if os.path.exists(candidate):
            return candidate
        parent = os.path.dirname(current)
        if parent == current:
            break
        current = parent
    return None


def _imagenet_class_to_idx(data_path):
    train_root = os.path.join(data_path, 'train')
    if os.path.isdir(train_root):
        classes = sorted(
            entry for entry in os.listdir(train_root)
            if os.path.isdir(os.path.join(train_root, entry))
        )
        if classes:
            return {cls_name: idx for idx, cls_name in enumerate(classes)}

    mapping_path = _find_file_upwards(data_path, 'LOC_synset_mapping.txt')
    if mapping_path:
        with open(mapping_path) as mapping_file:
            classes = sorted(
                line.split()[0] for line in mapping_file if line.strip()
            )
        return {cls_name: idx for idx, cls_name in enumerate(classes)}

    raise FileNotFoundError(
        f'Could not infer ImageNet classes from {train_root} or '
        'LOC_synset_mapping.txt'
    )


def _has_class_subdirs(root):
    if not os.path.isdir(root):
        return False
    return any(
        os.path.isdir(os.path.join(root, entry)) for entry in os.listdir(root)
    )


def _infer_num_classes(dataset, default=1000):
    if hasattr(dataset, 'classes'):
        return len(dataset.classes)
    if hasattr(dataset, 'class_to_idx'):
        return len(dataset.class_to_idx)
    return default


class ImageNetFlatValDataset(torch.utils.data.Dataset):
    def __init__(self, root, data_path, transform=None, target_transform=None,
                 loader=default_loader):
        self.root = root
        self.transform = transform
        self.target_transform = target_transform
        self.loader = loader

        solution_path = _find_file_upwards(data_path, 'LOC_val_solution.csv')
        if solution_path is None:
            raise FileNotFoundError(
                'Flat ImageNet val directory requires LOC_val_solution.csv'
            )

        class_to_idx = _imagenet_class_to_idx(data_path)
        samples = []
        with open(solution_path) as solution_file:
            next(solution_file, None)
            for line in solution_file:
                line = line.strip()
                if not line:
                    continue
                image_id, prediction = line.split(',', 1)
                synset = prediction.split()[0]
                image_path = os.path.join(root, f'{image_id}.JPEG')
                if os.path.exists(image_path):
                    samples.append((image_path, class_to_idx[synset]))

        if not samples:
            raise RuntimeError(f'Found 0 validation images in {root}')

        self.samples = samples
        self.targets = [target for _, target in samples]

    def __getitem__(self, index):
        path, target = self.samples[index]
        sample = self.loader(path)
        if self.transform is not None:
            sample = self.transform(sample)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return sample, target

    def __len__(self):
        return len(self.samples)


class INatDataset(ImageFolder):
    def __init__(self, root, train=True, year=2018, transform=None, target_transform=None,
                 category='name', loader=default_loader):
        self.transform = transform
        self.loader = loader
        self.target_transform = target_transform
        self.year = year
        # assert category in ['kingdom','phylum','class','order','supercategory','family','genus','name']
        path_json = os.path.join(
            root, f'{"train" if train else "val"}{year}.json')
        with open(path_json) as json_file:
            data = json.load(json_file)

        with open(os.path.join(root, 'categories.json')) as json_file:
            data_catg = json.load(json_file)

        path_json_for_targeter = os.path.join(root, f"train{year}.json")

        with open(path_json_for_targeter) as json_file:
            data_for_targeter = json.load(json_file)

        targeter = {}
        indexer = 0
        for elem in data_for_targeter['annotations']:
            king = []
            king.append(data_catg[int(elem['category_id'])][category])
            if king[0] not in targeter.keys():
                targeter[king[0]] = indexer
                indexer += 1
        self.nb_classes = len(targeter)

        self.samples = []
        for elem in data['images']:
            cut = elem['file_name'].split('/')
            target_current = int(cut[2])
            path_current = os.path.join(root, cut[0], cut[2], cut[3])

            categors = data_catg[target_current]
            target_current_true = targeter[categors[category]]
            self.samples.append((path_current, target_current_true))

    # __getitem__ and __len__ inherited from ImageFolder


def build_dataset(is_train, args):
    transform = build_transform(is_train, args)

    if args.data_set == 'CIFAR':
        dataset = datasets.CIFAR100(
            args.data_path, train=is_train, transform=transform)
        nb_classes = 100
    elif args.data_set == 'IMNET':
        prefix = 'train' if is_train else 'val'
        data_dir = os.path.join(args.data_path, f'{prefix}.tar')
        if os.path.exists(data_dir):
            dataset = TimmDatasetTar(data_dir, transform=transform)
        else:
            root = os.path.join(args.data_path, 'train' if is_train else 'val')
            if is_train or _has_class_subdirs(root):
                dataset = datasets.ImageFolder(root, transform=transform)
            else:
                dataset = ImageNetFlatValDataset(
                    root, args.data_path, transform=transform)
        nb_classes = _infer_num_classes(dataset, default=1000)
    elif args.data_set == 'IMNETEE':
        root = os.path.join(args.data_path, 'train' if is_train else 'val')
        dataset = datasets.ImageFolder(root, transform=transform)
        nb_classes = 10
    elif args.data_set == 'FLOWERS':
        root = os.path.join(args.data_path, 'train' if is_train else 'test')
        dataset = datasets.ImageFolder(root, transform=transform)
        if is_train:
            dataset = torch.utils.data.ConcatDataset(
                [dataset for _ in range(100)])
        nb_classes = 102
    elif args.data_set == 'INAT':
        dataset = INatDataset(args.data_path, train=is_train, year=2018,
                              category=args.inat_category, transform=transform)
        nb_classes = dataset.nb_classes
    elif args.data_set == 'INAT19':
        dataset = INatDataset(args.data_path, train=is_train, year=2019,
                              category=args.inat_category, transform=transform)
        nb_classes = dataset.nb_classes
    return dataset, nb_classes


def build_transform(is_train, args):
    resize_im = args.input_size > 32
    if is_train:
        # this should always dispatch to transforms_imagenet_train
        transform = create_transform(
            input_size=args.input_size,
            is_training=True,
            color_jitter=args.color_jitter,
            auto_augment=args.aa,
            interpolation=args.train_interpolation,
            re_prob=args.reprob,
            re_mode=args.remode,
            re_count=args.recount,
        )
        if not resize_im:
            # replace RandomResizedCropAndInterpolation with
            # RandomCrop
            transform.transforms[0] = transforms.RandomCrop(
                args.input_size, padding=4)
        return transform

    t = []
    if args.finetune:
        t.append(
            transforms.Resize((args.input_size, args.input_size),
                                interpolation=3)
        )
    else:
        if resize_im:
            size = int((256 / 224) * args.input_size)
            t.append(
                # to maintain same ratio w.r.t. 224 images
                transforms.Resize(size, interpolation=3),
            )
            t.append(transforms.CenterCrop(args.input_size))
    
    t.append(transforms.ToTensor())
    t.append(transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD))
    return transforms.Compose(t)
