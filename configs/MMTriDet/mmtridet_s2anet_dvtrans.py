_base_ = ['../_base_/datasets/dvtrans_online.py', '../_base_/schedules/schedule_1x.py',
          '../_base_/default_runtime.py']
custom_imports = dict(imports=['projects.MMTriDet'], allow_failed_imports=False)
find_unused_parameters = True

align_direction = 'rgb_to_ir'  # 'ir_to_rgb' or 'rgb_to_ir'

if align_direction not in ('ir_to_rgb', 'rgb_to_ir'):
    raise ValueError('align_direction must be ir_to_rgb or rgb_to_ir')

illum = dict(
    type='GenerateIlluminationWeight',
    img_key='img',
    out_key='illum_weight',
)
train_pipeline = [
    {{_base_.load_pair}},
    illum,
    {{_base_.load_boxes}},
    {{_base_.resize}},
    {{_base_.random_flip}},
    {{_base_.to_rbox}},
    {{_base_.filter_boxes}},
    {{_base_.pack}},
]
val_pipeline = [
    {{_base_.load_pair}},
    illum,
    {{_base_.resize}},
    {{_base_.load_boxes}},
    {{_base_.to_rbox}},
    {{_base_.pack}},
]
test_pipeline = list(val_pipeline)

train_dataloader = dict(
    dataset=dict(
        align_direction=align_direction,
        pipeline=train_pipeline,
    ),
)
val_dataloader = dict(
    dataset=dict(
        align_direction=align_direction,
        pipeline=val_pipeline,
    ),
)
test_dataloader = dict(
    dataset=dict(
        align_direction=align_direction,
        pipeline=test_pipeline,
    ),
)

backbone = dict(type='mmdet.MM_VSSM', out_indices=(0, 1, 2, 3),
                pretrained='weights/vssm/vssm_tiny_0230_ckpt_epoch_262.pth',
                dims=96, depths=(2, 2, 5, 2), ssm_d_state=1, ssm_dt_rank='auto',
                ssm_ratio=2., ssm_conv=3, ssm_conv_bias=False, forward_type='v05_noz',
                mlp_ratio=4., downsample_version='v3', patchembed_version='v2', drop_path_rate=.2)
matcher = dict(
    type='CFAR', in_indices=(0, 1, 2),
    coarse=dict(d_model=384, nhead=8, layer_names=['self', 'cross'] * 4, attention='linear'),
    match_coarse=dict(d_model=384, thr=.3, border_rm=2, train_coarse_percent=.3,
                      train_pad_num_gt_min=200, dsmax_temperature=.1,
                      loss_coarse=dict(type='CoarseMatchingLoss', focal_alpha=.25, focal_gamma=2.,
                                       pos_w=1., loss_weight=1.)),
    fine=dict(block_dims=[96, 192, 384], fine_window_size=5, medium_window_size=3,
              nhead_fine_level=8, nhead_medium_level=8, mlp_hidden_dim_coef=2),
    match_fine=dict(block_dims=[96, 192, 384], dsmax_temperature=.1, fine_window_size=5,
                    denser=False, thr=.1),
    loss_align=dict(type='mmdet.SmoothL1Loss', beta=.11, loss_weight=.1))

channels = [96, 192, 384, 768]
fusion = dict(
    type='PSHF', in_channels_list=channels, mode='concat_project', supervise_indices=(0, 1),
    pixel_base_level=0, hidden_channels=96, pixel_channels=64, growth_channels=32, num_dense_layers=3,
    use_selective_kernel=True, sk_dilations=(1, 2, 3), weight_activation='softmax',
    test_vis_cfg=dict(enable=False, save_dir='work_dirs/mmtridet_s2anet_dvtrans/fusion_vis', max_samples=50,
                      weight_indices=(0, 1), save_input=True, save_weights=True),
    loss_fusion=dict(type='FusionLoss', loss_grad_weight=1., loss_ssim_weight=1.,
                     loss_target_weight=1., grad_type='sobel', ssim_window=7, bg_weight=1., fg_weight=2.))
prompt = dict(
    type='SCS2P', in_channels_list=channels, class_names=('car', 'truck', 'bus', 'van', 'freight car'),
    text_encoder_type='clip',
    text_model_path='{{$MMTRIDET_TEXT_MODEL:weights/clip-vit-base-patch32}}',
    context_length=7, context_init_std=.02, text_embed_dim=512, visual_context_dim=256,
    score_embed_dim=128, pool_size=4, num_heads=8, channel_reduction=16, context_scale_init=.001,
    alpha_init=.001, logit_scale_init=10., logit_scale_max=100., score_bias_init=-4.5951198501,
    prompt_focal_alpha=.25, prompt_focal_gamma=2., prompt_loss_weight=2.,
    prompt_loss_level_weights=(1., 1., 1., 1.), dropout=0.)

strides = [8, 16, 32, 64, 128]
coder = dict(type='DeltaXYWHTRBBoxCoder', angle_version='le135', norm_factor=1, edge_swap=False,
             proj_xy=True, target_means=(0.,) * 5, target_stds=(1.,) * 5)
head = dict(num_classes=5, in_channels=256, stacked_convs=2, feat_channels=256,
            loss_cls=dict(type='mmdet.FocalLoss', use_sigmoid=True, gamma=2., alpha=.25, loss_weight=1.),
            loss_bbox=dict(type='mmdet.SmoothL1Loss', beta=.11, loss_weight=1.))
assign = dict(assigner=dict(type='mmdet.MaxIoUAssigner', pos_iou_thr=.5, neg_iou_thr=.4,
                            min_pos_iou=0, ignore_iof_thr=-1, iou_calculator=dict(type='RBboxOverlaps2D')),
              allowed_border=-1, pos_weight=-1, debug=False)
model = dict(
    type='MMTriDet', align_direction=align_direction,
    data_preprocessor=dict(type='mmdet.DetRGBTDataPreprocessor',
                           mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375],
                           mean2=[123.675, 116.28, 103.53], std2=[58.395, 57.12, 57.375],
                           bgr_to_rgb=True, pad_size_divisor=32, boxtype2tensor=False),
    backbone_vi=backbone.copy(), backbone_ir=backbone.copy(), matcher=matcher,
    fusion_supervisor=fusion, self_prompt_enhancer=prompt, self_prompt_fusion_input='guided',
    neck=dict(type='mmdet.FPN', in_channels=channels, out_channels=256, start_level=1,
              add_extra_convs='on_input', num_outs=5),
    bbox_head_init=dict(head, type='S2AHead', bbox_coder=dict(coder, use_box_type=False),
                        anchor_generator=dict(type='FakeRotatedAnchorGenerator', angle_version='le135',
                                              scales=[4], ratios=[1.], strides=strides)),
    bbox_head_refine=[dict(head, type='MMTriDetS2ARefineHead', bbox_coder=coder,
                           frm_cfg=dict(type='AlignConv', feat_channels=256, kernel_size=3, strides=strides),
                           anchor_generator=dict(type='PseudoRotatedAnchorGenerator', strides=strides))],
    train_cfg=dict(init=assign, refine=[assign.copy()], stage_loss_weights=[1.]),
    test_cfg=dict(nms_pre=2000, min_bbox_size=0, score_thr=.05,
                  nms=dict(type='nms_rotated', iou_threshold=.1), max_per_img=2000))

default_hooks = dict(checkpoint=dict(type='CheckpointHook', interval=1, max_keep_ckpts=2, save_best='auto'))
param_scheduler = [dict(type='LinearLR', start_factor=.001, by_epoch=False, begin=0, end=1000),
                   dict(type='MultiStepLR', begin=0, end=12, by_epoch=True, milestones=[8, 11], gamma=.1)]
optim_wrapper = dict(type='OptimWrapper', optimizer=dict(_delete_=True, type='AdamW', lr=.0001,
                     betas=(.9, .999), weight_decay=.05), clip_grad=dict(max_norm=35., norm_type=2))
