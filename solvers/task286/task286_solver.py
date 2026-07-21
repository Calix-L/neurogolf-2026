import onnx
from onnx import helper, TensorProto
import numpy as np
import math
import itertools

def build():
    # Constants
    indices_0 = np.array([0], dtype=np.int64)
    indices_8 = np.array([8], dtype=np.int64)
    scalar_one = np.array(1.0, dtype=np.float32)
    scalar_zero = np.array(0.0, dtype=np.float32)

    # Initializers
    init_indices_0 = helper.make_tensor('indices_0', TensorProto.INT64, [1], indices_0)
    init_indices_8 = helper.make_tensor('indices_8', TensorProto.INT64, [1], indices_8)
    init_one = helper.make_tensor('one', TensorProto.FLOAT, [], scalar_one)
    init_zero = helper.make_tensor('zero', TensorProto.FLOAT, [], scalar_zero)

    # Input and output
    X = helper.make_tensor_value_info('X', TensorProto.FLOAT, [1, 10, 30, 30])
    Y = helper.make_tensor_value_info('Y', TensorProto.FLOAT, [1, 10, 30, 30])

    nodes = []
    # Extract masks
    nodes.append(helper.make_node('Gather', ['X', 'indices_0'], ['empty_mask'], axis=1))
    nodes.append(helper.make_node('Gather', ['X', 'indices_8'], ['wall_mask'], axis=1))

    # Allowed mask = empty AND NOT wall
    nodes.append(helper.make_node('Sub', ['one', 'wall_mask'], ['one_minus_wall']))
    nodes.append(helper.make_node('Mul', ['empty_mask', 'one_minus_wall'], ['allowed_mask']))

    # Initialize even and odd states
    nodes.append(helper.make_node('Identity', ['X'], ['even_state']))
    nodes.append(helper.make_node('Mul', ['X', 'zero'], ['odd_state']))

    num_iters = 10  # enough for propagation in 30x30 grid
    for i in range(num_iters):
        # Zero out wall channel
        nodes.append(helper.make_node('Mul', ['even_state', 'one_minus_wall'], [f'even_no_wall_{i}']))
        nodes.append(helper.make_node('Mul', ['odd_state', 'one_minus_wall'], [f'odd_no_wall_{i}']))
        # Dilate with MaxPool (3x3, pad 1)
        nodes.append(helper.make_node('MaxPool', [f'even_no_wall_{i}'], [f'dilated_even_{i}'],
                                      kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1]))
        nodes.append(helper.make_node('MaxPool', [f'odd_no_wall_{i}'], [f'dilated_odd_{i}'],
                                      kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1]))
        # Swap parity and apply allowed mask
        nodes.append(helper.make_node('Mul', [f'dilated_odd_{i}', 'allowed_mask'], [f'new_even_{i}']))
        nodes.append(helper.make_node('Mul', [f'dilated_even_{i}', 'allowed_mask'], [f'new_odd_{i}']))
        # Update states
        nodes.append(helper.make_node('Add', ['even_state', f'new_even_{i}'], [f'even_state_{i}']))
        nodes.append(helper.make_node('Add', ['odd_state', f'new_odd_{i}'], [f'odd_state_{i}']))
        # Prepare for next iteration
        if i < num_iters - 1:
            nodes.append(helper.make_node('Identity', [f'even_state_{i}'], ['even_state']))
            nodes.append(helper.make_node('Identity', [f'odd_state_{i}'], ['odd_state']))
        else:
            # Final output: combine even and odd states (they are disjoint)
            nodes.append(helper.make_node('Add', [f'even_state_{i}', f'odd_state_{i}'], ['Y']))

    # Create graph and model
    graph = helper.make_graph(nodes, 'arc286', [X], [Y],
                              initializer=[init_indices_0, init_indices_8, init_one, init_zero])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 10)])
    model.ir_version = 10
    return model
