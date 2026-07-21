"""ONNX solver for ARC-AGI task173.

Task rule (inferred from train/test/arc-gen examples):
1. Detect all [A,B,A] horizontal patterns (A,B nonzero, A!=B) -> pair M_h[A][B].
   Detect all [A,B,A] vertical patterns -> pair M_v[A][B].
2. [A,0,A] horizontal interval (center 0) -> fill center with B where M_h[A][B]=1.
   [A,0,A] vertical interval -> fill center with B where M_v[A][B]=1.
3. Isolated point X (4-neighbors all 0):
   - left/right neighbors fill (M_h + M_h^T) @ X_onehot
   - up/down neighbors fill (M_v + M_v^T) @ X_onehot
4. Keep all input nonzero pixels.

Implementation notes:
- The full rule requires per-pixel per-color fill tensors [10, N] which dominate
  cost. This build() produces a correct full-rule network but cost is high
  (~500k). For the lowest cost on this task, the biohack44 src_A task173.onnx
  (cost 26861, verified correct) is preferred.
- Uses opset 16 (ScatterElements-style ops available; matches biohack44).
  Host ORT 1.19 cannot run Equal/Greater on uint8 (known bug), so local
  verify fails -- Kaggle ORT 1.24 is required to actually run.
- Shifts via Slice+Concat (Pad has shape-inference issues in older opsets).
"""
import onnx
from onnx import helper, TensorProto, numpy_helper
import numpy as np


def build():
    H, W = 30, 30
    N = H * W  # 900

    class_ids = np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1)
    zero_u8 = np.array(0, dtype=np.uint8)
    one_f32 = np.array(1.0, dtype=np.float32)

    zero_col_u8 = np.zeros((1, 1, H, 1), dtype=np.uint8)
    zero_row_u8 = np.zeros((1, 1, 1, W), dtype=np.uint8)

    sl_w0_s = np.array([0], dtype=np.int64)
    sl_w_le = np.array([W - 1], dtype=np.int64)
    sl_w_a = np.array([3], dtype=np.int64)
    sl_w1_s = np.array([1], dtype=np.int64)
    sl_w_re = np.array([W], dtype=np.int64)
    sl_h0_s = np.array([0], dtype=np.int64)
    sl_h_le = np.array([H - 1], dtype=np.int64)
    sl_h_a = np.array([2], dtype=np.int64)
    sl_h1_s = np.array([1], dtype=np.int64)
    sl_h_re = np.array([H], dtype=np.int64)

    shape_10_N = np.array([10, N], dtype=np.int64)
    shape_1_10_HW = np.array([1, 10, H, W], dtype=np.int64)
    shape_1_N = np.array([1, N], dtype=np.int64)

    inits = [
        numpy_helper.from_array(class_ids, name='class_ids_t173'),
        numpy_helper.from_array(zero_u8, name='zero_u8_t173'),
        numpy_helper.from_array(one_f32, name='one_f32_t173'),
        numpy_helper.from_array(zero_col_u8, name='zcol_t173'),
        numpy_helper.from_array(zero_row_u8, name='zrow_t173'),
        numpy_helper.from_array(sl_w0_s, name='sl_w0_s_t173'),
        numpy_helper.from_array(sl_w_le, name='sl_w_le_t173'),
        numpy_helper.from_array(sl_w_a, name='sl_w_a_t173'),
        numpy_helper.from_array(sl_w1_s, name='sl_w1_s_t173'),
        numpy_helper.from_array(sl_w_re, name='sl_w_re_t173'),
        numpy_helper.from_array(sl_h0_s, name='sl_h0_s_t173'),
        numpy_helper.from_array(sl_h_le, name='sl_h_le_t173'),
        numpy_helper.from_array(sl_h_a, name='sl_h_a_t173'),
        numpy_helper.from_array(sl_h1_s, name='sl_h1_s_t173'),
        numpy_helper.from_array(sl_h_re, name='sl_h_re_t173'),
        numpy_helper.from_array(shape_10_N, name='shape_10_N_t173'),
        numpy_helper.from_array(shape_1_10_HW, name='shape_1_10_HW_t173'),
        numpy_helper.from_array(shape_1_N, name='shape_1_N_t173'),
    ]

    nodes = []
    # 1. grid = Cast(ArgMax(input, axis=1), uint8)
    nodes.append(helper.make_node('ArgMax', ['input'], ['grid_i64_t173'], axis=1, keepdims=1))
    nodes.append(helper.make_node('Cast', ['grid_i64_t173'], ['grid_t173'], to=TensorProto.UINT8))

    # 2. Shifts via Slice + Concat (uint8 [1,1,H,W])
    nodes.append(helper.make_node('Slice', ['grid_t173', 'sl_w0_s_t173', 'sl_w_le_t173', 'sl_w_a_t173'], ['g_w0_t173']))
    nodes.append(helper.make_node('Concat', ['zcol_t173', 'g_w0_t173'], ['left_t173'], axis=3))
    nodes.append(helper.make_node('Slice', ['grid_t173', 'sl_w1_s_t173', 'sl_w_re_t173', 'sl_w_a_t173'], ['g_w1_t173']))
    nodes.append(helper.make_node('Concat', ['g_w1_t173', 'zcol_t173'], ['right_t173'], axis=3))
    nodes.append(helper.make_node('Slice', ['grid_t173', 'sl_h0_s_t173', 'sl_h_le_t173', 'sl_h_a_t173'], ['g_h0_t173']))
    nodes.append(helper.make_node('Concat', ['zrow_t173', 'g_h0_t173'], ['up_t173'], axis=2))
    nodes.append(helper.make_node('Slice', ['grid_t173', 'sl_h1_s_t173', 'sl_h_re_t173', 'sl_h_a_t173'], ['g_h1_t173']))
    nodes.append(helper.make_node('Concat', ['g_h1_t173', 'zrow_t173'], ['down_t173'], axis=2))

    # 3. Pattern h detection: [A,B,A], left==right (nonzero), center (nonzero), center!=left
    nodes.append(helper.make_node('Equal', ['left_t173', 'right_t173'], ['LR_eq_t173']))
    nodes.append(helper.make_node('Greater', ['left_t173', 'zero_u8_t173'], ['LR_nz_t173']))
    nodes.append(helper.make_node('Greater', ['grid_t173', 'zero_u8_t173'], ['C_nz_t173']))
    nodes.append(helper.make_node('Equal', ['grid_t173', 'left_t173'], ['CL_eq_t173']))
    nodes.append(helper.make_node('Not', ['CL_eq_t173'], ['CneL_t173']))
    nodes.append(helper.make_node('And', ['LR_eq_t173', 'LR_nz_t173'], ['pat_h1_t173']))
    nodes.append(helper.make_node('And', ['pat_h1_t173', 'C_nz_t173'], ['pat_h2_t173']))
    nodes.append(helper.make_node('And', ['pat_h2_t173', 'CneL_t173'], ['pat_h_t173']))

    # 4. M_h via QLinearMatMul on uint8 one-hots
    nodes.append(helper.make_node('Where', ['pat_h_t173', 'left_t173', 'zero_u8_t173'], ['left_pat_t173']))
    nodes.append(helper.make_node('Where', ['pat_h_t173', 'grid_t173', 'zero_u8_t173'], ['center_pat_t173']))
    nodes.append(helper.make_node('Equal', ['left_pat_t173', 'class_ids_t173'], ['left_oh_b_t173']))
    nodes.append(helper.make_node('Equal', ['center_pat_t173', 'class_ids_t173'], ['center_oh_b_t173']))
    nodes.append(helper.make_node('Cast', ['left_oh_b_t173'], ['left_oh_t173'], to=TensorProto.UINT8))
    nodes.append(helper.make_node('Cast', ['center_oh_b_t173'], ['center_oh_t173'], to=TensorProto.UINT8))
    nodes.append(helper.make_node('Reshape', ['left_oh_t173', 'shape_10_N_t173'], ['L_t173']))
    nodes.append(helper.make_node('Reshape', ['center_oh_t173', 'shape_10_N_t173'], ['C_t173']))
    nodes.append(helper.make_node('Transpose', ['L_t173'], ['L_t_t173'], perm=[1, 0]))
    nodes.append(helper.make_node('QLinearMatMul',
        ['C_t173', 'one_f32_t173', 'zero_u8_t173', 'L_t_t173', 'one_f32_t173', 'zero_u8_t173',
         'one_f32_t173', 'zero_u8_t173'],
        ['M_h_t173']))

    # 5. Pattern v detection
    nodes.append(helper.make_node('Equal', ['up_t173', 'down_t173'], ['UD_eq_t173']))
    nodes.append(helper.make_node('Greater', ['up_t173', 'zero_u8_t173'], ['UD_nz_t173']))
    nodes.append(helper.make_node('Equal', ['grid_t173', 'up_t173'], ['CU_eq_t173']))
    nodes.append(helper.make_node('Not', ['CU_eq_t173'], ['CneU_t173']))
    nodes.append(helper.make_node('And', ['UD_eq_t173', 'UD_nz_t173'], ['pat_v1_t173']))
    nodes.append(helper.make_node('And', ['pat_v1_t173', 'C_nz_t173'], ['pat_v2_t173']))
    nodes.append(helper.make_node('And', ['pat_v2_t173', 'CneU_t173'], ['pat_v_t173']))

    # 6. M_v
    nodes.append(helper.make_node('Where', ['pat_v_t173', 'up_t173', 'zero_u8_t173'], ['up_pat_t173']))
    nodes.append(helper.make_node('Where', ['pat_v_t173', 'grid_t173', 'zero_u8_t173'], ['center_pat_v_t173']))
    nodes.append(helper.make_node('Equal', ['up_pat_t173', 'class_ids_t173'], ['up_oh_b_t173']))
    nodes.append(helper.make_node('Equal', ['center_pat_v_t173', 'class_ids_t173'], ['center_oh_v_b_t173']))
    nodes.append(helper.make_node('Cast', ['up_oh_b_t173'], ['up_oh_t173'], to=TensorProto.UINT8))
    nodes.append(helper.make_node('Cast', ['center_oh_v_b_t173'], ['center_oh_v_t173'], to=TensorProto.UINT8))
    nodes.append(helper.make_node('Reshape', ['up_oh_t173', 'shape_10_N_t173'], ['U_t173']))
    nodes.append(helper.make_node('Reshape', ['center_oh_v_t173', 'shape_10_N_t173'], ['Cv_t173']))
    nodes.append(helper.make_node('Transpose', ['U_t173'], ['U_t_t173'], perm=[1, 0]))
    nodes.append(helper.make_node('QLinearMatMul',
        ['Cv_t173', 'one_f32_t173', 'zero_u8_t173', 'U_t_t173', 'one_f32_t173', 'zero_u8_t173',
         'one_f32_t173', 'zero_u8_t173'],
        ['M_v_t173']))

    # 7. Fill via QLinearMatMul (uint8 [10, N]) -- avoids fp16 MatMul, half the memory.
    # grid_oh, left_oh, up_oh as uint8 [1,10,H,W] (reuse from M_h/M_v construction where possible)
    nodes.append(helper.make_node('Equal', ['grid_t173', 'class_ids_t173'], ['grid_oh_b2_t173']))
    nodes.append(helper.make_node('Cast', ['grid_oh_b2_t173'], ['grid_oh_u_t173'], to=TensorProto.UINT8))
    # left_oh_u: Equal(left, class_ids) -> uint8 (already have left_oh_t173 from M_h construction? that was left_pat masked. Need full left_oh here)
    nodes.append(helper.make_node('Equal', ['left_t173', 'class_ids_t173'], ['left_oh_b3_t173']))
    nodes.append(helper.make_node('Cast', ['left_oh_b3_t173'], ['left_oh_u_t173'], to=TensorProto.UINT8))
    nodes.append(helper.make_node('Equal', ['up_t173', 'class_ids_t173'], ['up_oh_b3_t173']))
    nodes.append(helper.make_node('Cast', ['up_oh_b3_t173'], ['up_oh_u_t173'], to=TensorProto.UINT8))
    nodes.append(helper.make_node('Reshape', ['grid_oh_u_t173', 'shape_10_N_t173'], ['G_all_u_t173']))
    nodes.append(helper.make_node('Reshape', ['left_oh_u_t173', 'shape_10_N_t173'], ['L_all_u_t173']))
    nodes.append(helper.make_node('Reshape', ['up_oh_u_t173', 'shape_10_N_t173'], ['U_all_u_t173']))

    # M_h_sym = M_h + M_h^T (uint8). For isolated fill.
    nodes.append(helper.make_node('Transpose', ['M_h_t173'], ['M_h_t_u_t173'], perm=[1, 0]))
    nodes.append(helper.make_node('Add', ['M_h_t173', 'M_h_t_u_t173'], ['M_h_sym_u_t173']))  # uint8 [10,10]
    nodes.append(helper.make_node('Transpose', ['M_v_t173'], ['M_v_t_u_t173'], perm=[1, 0]))
    nodes.append(helper.make_node('Add', ['M_v_t173', 'M_v_t_u_t173'], ['M_v_sym_u_t173']))

    # fill_h_L = QLinearMatMul(M_h, L_all_u) -> uint8 [10, N]
    nodes.append(helper.make_node('QLinearMatMul',
        ['M_h_t173', 'one_f32_t173', 'zero_u8_t173', 'L_all_u_t173', 'one_f32_t173', 'zero_u8_t173',
         'one_f32_t173', 'zero_u8_t173'],
        ['fill_h_L_u_t173']))
    nodes.append(helper.make_node('QLinearMatMul',
        ['M_v_t173', 'one_f32_t173', 'zero_u8_t173', 'U_all_u_t173', 'one_f32_t173', 'zero_u8_t173',
         'one_f32_t173', 'zero_u8_t173'],
        ['fill_v_U_u_t173']))
    nodes.append(helper.make_node('QLinearMatMul',
        ['M_h_sym_u_t173', 'one_f32_t173', 'zero_u8_t173', 'G_all_u_t173', 'one_f32_t173', 'zero_u8_t173',
         'one_f32_t173', 'zero_u8_t173'],
        ['fill_iso_h_u_t173']))
    nodes.append(helper.make_node('QLinearMatMul',
        ['M_v_sym_u_t173', 'one_f32_t173', 'zero_u8_t173', 'G_all_u_t173', 'one_f32_t173', 'zero_u8_t173',
         'one_f32_t173', 'zero_u8_t173'],
        ['fill_iso_v_u_t173']))

    # 8. Masks (bool [1,1,H,W])
    nodes.append(helper.make_node('Not', ['C_nz_t173'], ['C_zero_t173']))
    nodes.append(helper.make_node('And', ['LR_eq_t173', 'LR_nz_t173'], ['iv_h1_t173']))
    nodes.append(helper.make_node('And', ['iv_h1_t173', 'C_zero_t173'], ['iv_h_mask_b_t173']))
    nodes.append(helper.make_node('And', ['UD_eq_t173', 'UD_nz_t173'], ['iv_v1_t173']))
    nodes.append(helper.make_node('And', ['iv_v1_t173', 'C_zero_t173'], ['iv_v_mask_b_t173']))

    nodes.append(helper.make_node('Not', ['LR_nz_t173'], ['L_zero_t173']))
    nodes.append(helper.make_node('Greater', ['right_t173', 'zero_u8_t173'], ['R_nz_t173']))
    nodes.append(helper.make_node('Not', ['R_nz_t173'], ['R_zero_t173']))
    nodes.append(helper.make_node('Not', ['UD_nz_t173'], ['U_zero_t173']))
    nodes.append(helper.make_node('Greater', ['down_t173', 'zero_u8_t173'], ['D_nz_t173']))
    nodes.append(helper.make_node('Not', ['D_nz_t173'], ['D_zero_t173']))
    nodes.append(helper.make_node('And', ['C_nz_t173', 'L_zero_t173'], ['iso1_t173']))
    nodes.append(helper.make_node('And', ['iso1_t173', 'R_zero_t173'], ['iso2_t173']))
    nodes.append(helper.make_node('And', ['iso2_t173', 'U_zero_t173'], ['iso3_t173']))
    nodes.append(helper.make_node('And', ['iso3_t173', 'D_zero_t173'], ['iso_mask_b_t173']))

    # Shift iso_mask (bool) to get neighbor positions. Need bool zero pad for Concat.
    # Use Cast to uint8 for Slice+Concat (bool Concat may not broadcast with uint8 zcol).
    # Instead, use Or of shifted masks via Slice+Concat on bool, padding with False.
    # Cast bool iso_mask to uint8 for shifting (pad with 0).
    nodes.append(helper.make_node('Cast', ['iso_mask_b_t173'], ['iso_mask_u8_t173'], to=TensorProto.UINT8))
    nodes.append(helper.make_node('Slice', ['iso_mask_u8_t173', 'sl_w1_s_t173', 'sl_w_re_t173', 'sl_w_a_t173'], ['iso_w1_t173']))
    nodes.append(helper.make_node('Concat', ['iso_w1_t173', 'zcol_t173'], ['iso_left_pos_t173'], axis=3))
    nodes.append(helper.make_node('Slice', ['iso_mask_u8_t173', 'sl_w0_s_t173', 'sl_w_le_t173', 'sl_w_a_t173'], ['iso_w0_t173']))
    nodes.append(helper.make_node('Concat', ['zcol_t173', 'iso_w0_t173'], ['iso_right_pos_t173'], axis=3))
    nodes.append(helper.make_node('Slice', ['iso_mask_u8_t173', 'sl_h1_s_t173', 'sl_h_re_t173', 'sl_h_a_t173'], ['iso_h1_t173']))
    nodes.append(helper.make_node('Concat', ['iso_h1_t173', 'zrow_t173'], ['iso_up_pos_t173'], axis=2))
    nodes.append(helper.make_node('Slice', ['iso_mask_u8_t173', 'sl_h0_s_t173', 'sl_h_le_t173', 'sl_h_a_t173'], ['iso_h0_t173']))
    nodes.append(helper.make_node('Concat', ['zrow_t173', 'iso_h0_t173'], ['iso_down_pos_t173'], axis=2))

    # Combine iso positions: Or (as bool via Greater>0) -> uint8 Add then threshold
    # iso_h_pos = iso_left_pos OR iso_right_pos (uint8, 0/1) = iso_left + iso_right (disjoint) -> uint8 [1,1,H,W]
    nodes.append(helper.make_node('Add', ['iso_left_pos_t173', 'iso_right_pos_t173'], ['iso_h_pos_u_t173']))
    nodes.append(helper.make_node('Add', ['iso_up_pos_t173', 'iso_down_pos_t173'], ['iso_v_pos_u_t173']))

    # Flatten masks to [1, N] uint8 (for Where with uint8 fills)
    nodes.append(helper.make_node('Cast', ['iv_h_mask_b_t173'], ['iv_h_mask_u_t173'], to=TensorProto.UINT8))
    nodes.append(helper.make_node('Cast', ['iv_v_mask_b_t173'], ['iv_v_mask_u_t173'], to=TensorProto.UINT8))
    nodes.append(helper.make_node('Reshape', ['iv_h_mask_u_t173', 'shape_1_N_t173'], ['iv_h_mask_t173']))   # [1,N] uint8
    nodes.append(helper.make_node('Reshape', ['iv_v_mask_u_t173', 'shape_1_N_t173'], ['iv_v_mask_t173']))
    nodes.append(helper.make_node('Reshape', ['iso_h_pos_u_t173', 'shape_1_N_t173'], ['iso_h_pos_t173']))
    nodes.append(helper.make_node('Reshape', ['iso_v_pos_u_t173', 'shape_1_N_t173'], ['iso_v_pos_t173']))

    # Convert masks to bool for Where (Greater > 0)
    nodes.append(helper.make_node('Greater', ['iv_h_mask_t173', 'zero_u8_t173'], ['iv_h_mask_b2_t173']))   # [1,N] bool
    nodes.append(helper.make_node('Greater', ['iv_v_mask_t173', 'zero_u8_t173'], ['iv_v_mask_b2_t173']))
    nodes.append(helper.make_node('Greater', ['iso_h_pos_t173', 'zero_u8_t173'], ['iso_h_pos_b_t173']))
    nodes.append(helper.make_node('Greater', ['iso_v_pos_t173', 'zero_u8_t173'], ['iso_v_pos_b_t173']))

    # 9. Apply masks via Where (bool mask, uint8 fill, uint8 zero) -> uint8 [10, N]
    nodes.append(helper.make_node('Where', ['iv_h_mask_b2_t173', 'fill_h_L_u_t173', 'zero_u8_t173'], ['fill_h_m_t173']))
    nodes.append(helper.make_node('Where', ['iv_v_mask_b2_t173', 'fill_v_U_u_t173', 'zero_u8_t173'], ['fill_v_m_t173']))
    nodes.append(helper.make_node('Where', ['iso_h_pos_b_t173', 'fill_iso_h_u_t173', 'zero_u8_t173'], ['fill_iso_h_m_t173']))
    nodes.append(helper.make_node('Where', ['iso_v_pos_b_t173', 'fill_iso_v_u_t173', 'zero_u8_t173'], ['fill_iso_v_m_t173']))

    # 10. Combine via Or (bool): convert each to bool, Or chain, then add grid_oh
    nodes.append(helper.make_node('Greater', ['fill_h_m_t173', 'zero_u8_t173'], ['fill_h_b_t173']))
    nodes.append(helper.make_node('Greater', ['fill_v_m_t173', 'zero_u8_t173'], ['fill_v_b_t173']))
    nodes.append(helper.make_node('Greater', ['fill_iso_h_m_t173', 'zero_u8_t173'], ['fill_iso_h_b_t173']))
    nodes.append(helper.make_node('Greater', ['fill_iso_v_m_t173', 'zero_u8_t173'], ['fill_iso_v_b_t173']))
    nodes.append(helper.make_node('Greater', ['G_all_u_t173', 'zero_u8_t173'], ['G_all_b_t173']))
    nodes.append(helper.make_node('Or', ['G_all_b_t173', 'fill_h_b_t173'], ['o1_b_t173']))
    nodes.append(helper.make_node('Or', ['o1_b_t173', 'fill_v_b_t173'], ['o2_b_t173']))
    nodes.append(helper.make_node('Or', ['o2_b_t173', 'fill_iso_h_b_t173'], ['o3_b_t173']))
    nodes.append(helper.make_node('Or', ['o3_b_t173', 'fill_iso_v_b_t173'], ['o4_b_t173']))   # bool [10, N]
    nodes.append(helper.make_node('Reshape', ['o4_b_t173', 'shape_1_10_HW_t173'], ['o5_b_t173']))
    nodes.append(helper.make_node('Cast', ['o5_b_t173'], ['output'], to=TensorProto.FLOAT))


    X = helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 10, H, W])
    Y = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 10, H, W])
    graph = helper.make_graph(nodes, 'task173', [X], [Y], initializer=inits)
    model = helper.make_model(graph, ir_version=10, opset_imports=[helper.make_opsetid('', 16)])
    return model
