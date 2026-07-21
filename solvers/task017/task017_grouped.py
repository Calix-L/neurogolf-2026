#!/usr/bin/env python3
"""Build task017 classifiers restricted by a cheap visible-colour signature."""

from pathlib import Path
import argparse
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
OUTDIR = Path(__file__).resolve().parent


def add_init(model, array, name):
    model.graph.initializer.append(numpy_helper.from_array(np.asarray(array), name))


def build(drop: int):
    model = onnx.load(ROOT / 'tmp_v98' / 'task017.onnx')
    arrays = {x.name: numpy_helper.to_array(x) for x in model.graph.initializer}
    samples = arrays['candidate_samples'][0]
    params = arrays['candidate_params']
    sample_idx = arrays['sample_nd_idx']
    keep = [i for i in range(9) if i != drop] if drop >= 0 else list(range(9))
    k = len(keep)
    samples = samples[:, keep].copy()
    sample_idx = sample_idx[:, :, keep, :].copy()

    groups = [
        np.where(params[:, 0] == 4)[0],
        np.where(params[:, 0] == 5)[0],
        np.where((((params[:, 0] == 6) | (params[:, 0] == 7)) & (params[:, 1] <= 5)) |
                 (params[:, 0] == 8))[0],
        np.where((params[:, 0] == 6) & (params[:, 1] == 6))[0],
        np.where((params[:, 0] == 7) & (params[:, 1] >= 6))[0],
        np.where(params[:, 0] == 9)[0],
    ]
    width = max(map(len, groups))
    assert width == 40 and sorted(np.concatenate(groups).tolist()) == list(range(106))
    group_indices = np.stack([np.pad(g.astype(np.int32), (0, width-len(g)),
                                     constant_values=int(g[0])) for g in groups])
    # key = 2*highest_visible_colour + presence(colour 4)
    key_to_group = np.zeros(20, np.int64)
    for key, group in [(6, 0), (11, 1), (12, 2), (13, 3), (15, 4), (18, 5), (19, 5)]:
        key_to_group[key] = group

    old_prefix_outputs = {'sample_planes','input_sample_i64','input_sample_u8','matches_b',
                          'matches_u8','scores_i32','best_id_2d','best_id',
                          'selected_params_u8'}
    suffix = []
    for node in model.graph.node:
        if any(o in old_prefix_outputs for o in node.output):
            continue
        suffix.append(node)
    # selected_params_u8 is recreated below, so existing component gathers remain.
    nodes = [
        helper.make_node('ReduceMax', ['input','axes_spatial'], ['presence'], keepdims=0),
        helper.make_node('Mul', ['presence','colour_ids_f'], ['weighted_presence']),
        helper.make_node('ArgMax', ['weighted_presence'], ['highest'], axis=1, keepdims=0),
        helper.make_node('Gather', ['presence','idx_four'], ['present4_f'], axis=1),
        helper.make_node('Cast', ['present4_f'], ['present4'], to=TensorProto.INT64),
        helper.make_node('Mul', ['highest','const_two_i64'], ['twice_highest']),
        helper.make_node('Add', ['twice_highest','present4'], ['group_key']),
        helper.make_node('Gather', ['key_to_group','group_key'], ['group_ranked'], axis=0),
        helper.make_node('Squeeze', ['group_ranked','axes_01'], ['group_id']),
        helper.make_node('Gather', ['group_indices','group_id'], ['candidate_ids'], axis=0),
        helper.make_node('Gather', ['candidate_samples','candidate_ids'], ['selected_samples'], axis=0),
        helper.make_node('GatherND', ['input','sample_nd_idx'], ['sample_planes'], batch_dims=2),
        helper.make_node('ArgMax', ['sample_planes'], ['input_sample_i64'], axis=1, keepdims=1),
        helper.make_node('Cast', ['input_sample_i64'], ['input_sample_u8'], to=TensorProto.UINT8),
        helper.make_node('Equal', ['selected_samples','input_sample_u8'], ['matches_b']),
        helper.make_node('Cast', ['matches_b'], ['matches_u8'], to=TensorProto.UINT8),
        helper.make_node('QLinearMatMul', ['matches_u8','unit_scale','zero_u8',
                                          'onesk','unit_scale','zero_u8',
                                          'unit_scale','zero_u8'], ['scores_u8']),
        helper.make_node('ArgMax', ['scores_u8'], ['local_id_2d'], axis=1, keepdims=0),
        helper.make_node('Squeeze', ['local_id_2d','idx_len'], ['local_id']),
        helper.make_node('Gather', ['candidate_ids','local_id'], ['best_id_i32'], axis=0),
        helper.make_node('Cast', ['best_id_i32'], ['best_id'], to=TensorProto.INT64),
        helper.make_node('Gather', ['candidate_params','best_id'], ['selected_params_u8'], axis=0),
    ]
    del model.graph.node[:]
    model.graph.node.extend(nodes + suffix)
    replace = {'candidate_samples','sample_nd_idx','ones9'}
    kept = [x for x in model.graph.initializer if x.name not in replace]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    add_init(model, samples, 'candidate_samples')
    add_init(model, sample_idx, 'sample_nd_idx')
    add_init(model, np.ones((k,1), np.uint8), 'onesk')
    add_init(model, np.asarray([2,3], np.int64), 'axes_spatial')
    add_init(model, np.arange(10, dtype=np.float32), 'colour_ids_f')
    add_init(model, np.asarray([4], np.int64), 'idx_four')
    add_init(model, np.asarray(2, np.int64), 'const_two_i64')
    add_init(model, np.asarray([0,1], np.int64), 'axes_01')
    add_init(model, key_to_group, 'key_to_group')
    add_init(model, group_indices, 'group_indices')
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    name = f'task017_grouped_drop{drop}.onnx' if drop >= 0 else 'task017_grouped_k9.onnx'
    onnx.save(model, OUTDIR / name)
    print(OUTDIR / name)


if __name__ == '__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--drop',type=int,default=-1); a=ap.parse_args()
    build(a.drop)
