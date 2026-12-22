# Paired DVTrans images with training affine supervision data.
custom_imports = dict(
    imports=['projects.dvtrans.dataset'],
    allow_failed_imports=False,
)
data_root = '{{$DVTRANS_DATA_ROOT:../DVMA}}'
input_size = (480, 384)  # width, height

load_pair = dict(
    type='mmrotate.LoadRGBTImageFromFile',
)
load_boxes = dict(
    type='mmrotate.LoadRGBTAnnotations',
    with_bbox=True,
    box_type='qbox',
)
resize = dict(
    type='DVTransResize',
    scale=input_size,
)
random_flip = dict(
    type='mmrotate.RandomFlipRGBT',
    prob=0.5,
    direction=['horizontal', 'vertical', 'diagonal'],
)
to_rbox = dict(
    type='ConvertBoxType',
    box_type_mapping=dict(
        gt_bboxes='rbox',
        gt_bboxes2='rbox',
    ),
)
filter_boxes = dict(
    type='mmdet.FilterAnnotations',
    min_gt_bbox_wh=(1e-2, 1e-2),
)
pack = dict(
    type='PackDVTransInputs',
)

# The packer updates trans_matrix for image resizing and flipping.
train_pipeline = [
    load_pair,
    load_boxes,
    resize,
    random_flip,
    to_rbox,
    filter_boxes,
    pack,
]

# Load eval annotations after resizing so DOTAMetric gets original-image GT.
val_pipeline = [
    load_pair,
    resize,
    load_boxes,
    to_rbox,
    pack,
]
test_pipeline = list(val_pipeline)

train_dataloader = dict(
    batch_size=2,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(
        type='DefaultSampler',
        shuffle=True,
    ),
    dataset=dict(
        type='DVTransDataset',
        data_root=data_root,
        ann_file='trainlabel_transformed',
        aux_ann_file='trainlabelr_transformed',
        align_param_dir='train_transform_params',
        img_suffix='jpg',
        data_prefix=dict(
            img_path='trainimg_transformed',
            img_path2='trainimgr_transformed',
        ),
        pipeline=train_pipeline,
        test_mode=False,
    ),
)

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(
        type='DefaultSampler',
        shuffle=False,
    ),
    dataset=dict(
        type='DVTransDataset',
        data_root=data_root,
        ann_file='vallabel_transformed',
        aux_ann_file='vallabelr_transformed',
        align_param_dir='val_transform_params',
        img_suffix='jpg',
        data_prefix=dict(
            img_path='valimg_transformed',
            img_path2='valimgr_transformed',
        ),
        pipeline=val_pipeline,
        test_mode=True,
    ),
)

test_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(
        type='DefaultSampler',
        shuffle=False,
    ),
    dataset=dict(
        type='DVTransDataset',
        data_root=data_root,
        ann_file='testlabel_transformed',
        aux_ann_file='testlabelr_transformed',
        align_param_dir='test_transform_params',
        img_suffix='jpg',
        data_prefix=dict(
            img_path='testimg_transformed',
            img_path2='testimgr_transformed',
        ),
        pipeline=test_pipeline,
        test_mode=True,
    ),
)

val_evaluator = dict(
    type='DOTAMetric',
    metric='mAP',
)
test_evaluator = dict(
    type='DOTAMetric',
    metric='mAP',
    iou_thrs=[0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95],
)
