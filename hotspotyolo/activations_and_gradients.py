# import torch

# class ActivationsAndGradients:
#     """ Class for extracting activations and
#     registering gradients from targetted intermediate layers """

#     def __init__(self, model, target_layers, reshape_transform):
#         self.model = model
#         self.gradients = []
#         self.activations = []
#         self.reshape_transform = reshape_transform
#         self.handles = []
#         for target_layer in target_layers:
#             self.handles.append(
#                 target_layer.register_forward_hook(self.save_activation))
#             # Because of https://github.com/pytorch/pytorch/issues/61519,
#             # we don't use backward hook to record gradients.
#             self.handles.append(
#                 target_layer.register_forward_hook(self.save_gradient))

#     def save_activation(self, module, input, output):
#         if isinstance(output, (list, tuple)):
#             # Heuristic: use the last tensor in the list/tuple for CAM
#             # This is often the most semantically rich feature map.
#             activation = output[-1]
#             print("Activation is list or tuple. Using the last element for CAM.")
#         else:
#             print("Activation is tensor.")
#             activation = output


#         if self.reshape_transform is not None:
#             activation = self.reshape_transform(activation)
#         print("hello")
#         self.activations.append(activation.cpu().detach())

#     def save_gradient(self, module, input, output):
#         if not hasattr(output, "requires_grad") or not output.requires_grad:
#             # You can only register hooks on tensor requires grad.
#             return

#         # Gradients are computed in reverse order
#         def _store_grad(grad):
#             if self.reshape_transform is not None:
#                 grad = self.reshape_transform(grad)
#             self.gradients = [grad.cpu().detach()] + self.gradients

#         output.register_hook(_store_grad)

#     def post_process(self, result):
#         if self.model.end2end:
#             logits_ = result[:, :, 4:]
#             boxes_ = result[:, :, :4]
#             sorted, indices = torch.sort(logits_[:, :, 0], descending=True)
#             return logits_[0][indices[0]], boxes_[0][indices[0]]
#         elif self.model.task == 'detect':
#             logits_ = result[:, 4:]
#             boxes_ = result[:, :4]
#             sorted, indices = torch.sort(logits_.max(1)[0], descending=True)
#             return torch.transpose(logits_[0], dim0=0, dim1=1)[indices[0]], torch.transpose(boxes_[0], dim0=0, dim1=1)[indices[0]]
#         elif self.model.task == 'segment':
#             logits_ = result[0][:, 4:4 + self.model.nc]
#             boxes_ = result[0][:, :4]
#             mask_p, mask_nm = result[1][2].squeeze(), result[1][1].squeeze().transpose(1, 0)
#             c, h, w = mask_p.size()
#             mask = (mask_nm @ mask_p.view(c, -1))
#             sorted, indices = torch.sort(logits_.max(1)[0], descending=True)
#             return torch.transpose(logits_[0], dim0=0, dim1=1)[indices[0]], torch.transpose(boxes_[0], dim0=0, dim1=1)[indices[0]], mask[indices[0]]
#         elif self.model.task == 'pose':
#             logits_ = result[:, 4:4 + self.model.nc]
#             boxes_ = result[:, :4]
#             poses_ = result[:, 4 + self.model.nc:]
#             sorted, indices = torch.sort(logits_.max(1)[0], descending=True)
#             return torch.transpose(logits_[0], dim0=0, dim1=1)[indices[0]], torch.transpose(boxes_[0], dim0=0, dim1=1)[indices[0]], torch.transpose(poses_[0], dim0=0, dim1=1)[indices[0]]
#         elif self.model.task == 'obb':
#             logits_ = result[:, 4:4 + self.model.nc]
#             boxes_ = result[:, :4]
#             angles_ = result[:, 4 + self.model.nc:]
#             sorted, indices = torch.sort(logits_.max(1)[0], descending=True)
#             return torch.transpose(logits_[0], dim0=0, dim1=1)[indices[0]], torch.transpose(boxes_[0], dim0=0, dim1=1)[indices[0]], torch.transpose(angles_[0], dim0=0, dim1=1)[indices[0]]
#         elif self.model.task == 'classify':
#             return result[0]
  
#     def __call__(self, x):
#         self.gradients = []
#         self.activations = []
#         model_output = self.model(x)
#         if self.model.task == 'detect':
#             post_result, pre_post_boxes = self.post_process(model_output[0])
#             return [[post_result, pre_post_boxes]]
#         elif self.model.task == 'segment':
#             post_result, pre_post_boxes, pre_post_mask = self.post_process(model_output)
#             return [[post_result, pre_post_boxes, pre_post_mask]]
#         elif self.model.task == 'pose':
#             post_result, pre_post_boxes, pre_post_pose = self.post_process(model_output[0])
#             return [[post_result, pre_post_boxes, pre_post_pose]]
#         elif self.model.task == 'obb':
#             post_result, pre_post_boxes, pre_post_angle = self.post_process(model_output[0])
#             return [[post_result, pre_post_boxes, pre_post_angle]]
#         elif self.model.task == 'classify':
#             data = self.post_process(model_output)
#             return [data]

#     def release(self):
#         for handle in self.handles:
#             handle.remove()



# worked for sota

import torch


class ActivationsAndGradients:
    """ Class for extracting activations and
    registering gradients from targetted intermediate layers """


    def __init__(self, model, target_layers, reshape_transform):
        self.model = model
        self.gradients = []
        self.activations = []
        self.reshape_transform = reshape_transform
        self.handles = []
        for target_layer in target_layers:
            self.handles.append(
                target_layer.register_forward_hook(self.save_activation))
            # Because of [https://github.com/pytorch/pytorch/issues/61519](https://github.com/pytorch/pytorch/issues/61519),
            # we don't use backward hook to record gradients.
            self.handles.append(
                target_layer.register_forward_hook(self.save_gradient))


    def save_activation(self, module, input, output):
        if isinstance(output, (list, tuple)):
            activation = output[-1]
            print("Activation is list or tuple. Using the last element for CAM.")
        else:
            activation = output
            print("Activation is a single tensor.")


        if self.reshape_transform is not None:
            activation = self.reshape_transform(activation)
        self.activations.append(activation.cpu().detach())


    def save_gradient(self, module, input, output):
        if isinstance(output, (list, tuple)):
            tensor_for_hook = output[-1]
        else:
            tensor_for_hook = output

        print(f"--- Attaching backward hook to tensor of type: {type(tensor_for_hook)} ---")
        if not hasattr(tensor_for_hook, "requires_grad") or not tensor_for_hook.requires_grad:
            print("--- WARNING: Tensor does not require grad. Gradients will be None. ---")
            # We will still register the hook to see what happens.
        
        def _store_grad(grad):
            print(f"--- BACKWARD HOOK FIRED (_store_grad) ---")
            if grad is None:
                print("--- ERROR: The gradient received by the hook is None! This is the cause of the crash. ---")
            else:
                print(f"--- Gradient received with shape: {grad.shape} ---")
            
            if self.reshape_transform is not None:
                grad = self.reshape_transform(grad)
            
            # Store the gradient, even if it's None, to prevent a crash here
            if grad is not None:
                self.gradients = [grad.cpu().detach()] + self.gradients
            else:
                self.gradients = [None] + self.gradients


        if hasattr(tensor_for_hook, "requires_grad") and tensor_for_hook.requires_grad:
            tensor_for_hook.register_hook(_store_grad)
        else:
            print("--- SKIPPING hook registration: Tensor still has no gradients. ---")


    def post_process(self, result):
        # result is the raw output from the model's detection head
        # Shape: [batch_size, num_classes + 4 (box), num_proposals]
        if self.model.task == 'detect':
            pred = result.transpose(1, 2)  # -> [batch, num_proposals, num_classes + 4]
            pred = pred[0] # -> [num_proposals, num_classes + 4], remove batch dim

            boxes = pred[:, :4]
            logits = pred[:, 4:]
            
            # Sort by the max confidence score for each proposal
            confidences, _ = logits.max(1)
            _, indices = torch.sort(confidences, descending=True)
            
            # Return the sorted tensors, which are still attached to the graph
            return logits[indices], boxes[indices]
        
        # Add robust post-processing for other tasks if needed
        # For now, we focus on the 'detect' task as it's the one you're using
        else:
            # Fallback to a simpler logic for other tasks
            return result[0], result[0]
 
    def __call__(self, x):
        self.gradients = []
        self.activations = []
        print("--- Running model forward pass in ActivationsAndGradients.__call__ ---")
        
        import torch
        from unittest.mock import patch

        # Force input to require grad
        x = x.detach().requires_grad_(True)

        # Temporarily mock torch.inference_mode and torch.no_grad to allow gradients
        # even if decorators are applied in the framework.
        with patch('torch.inference_mode', return_value=torch.enable_grad()):
            with patch('torch.no_grad', return_value=torch.enable_grad()):
                with torch.enable_grad():
                    model_output = self.model(x)

        if self.model.task == 'detect':
            # `model_output` from YOLO is a tuple, first element is the detections
            post_result_logits, pre_post_boxes = self.post_process(model_output[0])
            # Wrap the tensors in a list for the CAM library
            return [[post_result_logits, pre_post_boxes]]
        else:
            # Fallback for other tasks
            return [model_output[0]]


    def release(self):
        for handle in self.handles:
            handle.remove()



# import torch

# class ActivationsAndGradients:
#     def __init__(self, model, target_layers, reshape_transform):
#         self.model = model
#         self.gradients = []
#         self.activations = []
#         self.reshape_transform = reshape_transform
#         self.handles = []
#         for target_layer in target_layers:
#             self.handles.append(target_layer.register_forward_hook(self.save_activation))
#             # Use a full backward hook for better compatibility
#             self.handles.append(target_layer.register_full_backward_hook(self.save_gradient))

#     def save_activation(self, module, input, output):
#         self.activations.append(output.cpu().detach())

#     def save_gradient(self, module, grad_input, grad_output):
#         self.gradients.append(grad_output[0].cpu().detach())

#     def __call__(self, x):
#         self.gradients = []
#         self.activations = []
#         # Return raw model output in a list for the CAM library
#         return [self.model(x)[0]]

#     def release(self):
#         for handle in self.handles:
#             handle.remove()







