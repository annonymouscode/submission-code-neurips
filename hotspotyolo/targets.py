import torch
from tqdm import trange

# class yolo_detect_target(torch.nn.Module):
#     def __init__(self, ouput_type, conf, ratio, end2end) -> None:
#         super().__init__()
#         self.ouput_type = ouput_type
#         self.conf = conf
#         self.ratio = ratio
#         self.end2end = end2end
    
#     def forward(self, data):
#         post_result, pre_post_boxes = data
#         result = []
#         for i in trange(int(post_result.size(0) * self.ratio)):
#             if (self.end2end and float(post_result[i, 0]) < self.conf) or (not self.end2end and float(post_result[i].max()) < self.conf):
#                 break
#             if self.ouput_type == 'class' or self.ouput_type == 'all':
#                 if self.end2end:
#                     result.append(post_result[i, 0])
#                 else:
#                     result.append(post_result[i].max())
#             elif self.ouput_type == 'box' or self.ouput_type == 'all':
#                 for j in range(4):
#                     result.append(pre_post_boxes[i, j])
#         return sum(result)

# class yolo_segment_target(yolo_detect_target):
#     def __init__(self, ouput_type, conf, ratio, end2end):
#         super().__init__(ouput_type, conf, ratio, end2end)
    
#     def forward(self, data):
#         post_result, pre_post_boxes, pre_post_mask = data
#         result = []
#         for i in trange(int(post_result.size(0) * self.ratio)):
#             if float(post_result[i].max()) < self.conf:
#                 break
#             if self.ouput_type == 'class' or self.ouput_type == 'all':
#                 result.append(post_result[i].max())
#             elif self.ouput_type == 'box' or self.ouput_type == 'all':
#                 for j in range(4):
#                     result.append(pre_post_boxes[i, j])
#             elif self.ouput_type == 'segment' or self.ouput_type == 'all':
#                 result.append(pre_post_mask[i].mean())
#         return sum(result)

# class yolo_pose_target(yolo_detect_target):
#     def __init__(self, ouput_type, conf, ratio, end2end):
#         super().__init__(ouput_type, conf, ratio, end2end)
    
#     def forward(self, data):
#         post_result, pre_post_boxes, pre_post_pose = data
#         result = []
#         for i in trange(int(post_result.size(0) * self.ratio)):
#             if float(post_result[i].max()) < self.conf:
#                 break
#             if self.ouput_type == 'class' or self.ouput_type == 'all':
#                 result.append(post_result[i].max())
#             elif self.ouput_type == 'box' or self.ouput_type == 'all':
#                 for j in range(4):
#                     result.append(pre_post_boxes[i, j])
#             elif self.ouput_type == 'pose' or self.ouput_type == 'all':
#                 result.append(pre_post_pose[i].mean())
#         return sum(result)

# class yolo_obb_target(yolo_detect_target):
#     def __init__(self, ouput_type, conf, ratio, end2end):
#         super().__init__(ouput_type, conf, ratio, end2end)
    
#     def forward(self, data):
#         post_result, pre_post_boxes, pre_post_angle = data
#         result = []
#         for i in trange(int(post_result.size(0) * self.ratio)):
#             if float(post_result[i].max()) < self.conf:
#                 break
#             if self.ouput_type == 'class' or self.ouput_type == 'all':
#                 result.append(post_result[i].max())
#             elif self.ouput_type == 'box' or self.ouput_type == 'all':
#                 for j in range(4):
#                     result.append(pre_post_boxes[i, j])
#             elif self.ouput_type == 'obb' or self.ouput_type == 'all':
#                 result.append(pre_post_angle[i])
#         return sum(result)

# class yolo_classify_target(yolo_detect_target):
#     def __init__(self, ouput_type, conf, ratio, end2end):
#         super().__init__(ouput_type, conf, ratio, end2end)
    
#     def forward(self, data):
#         return data.max()




# worked for sota

def get_loss_from_detections(logits, boxes, output_type, conf, ratio):
    """
    A graph-friendly function to compute the CAM loss from detections.
    It uses tensor masking and avoids Python loops or `float()` calls.
    """
    # Get the max confidence score for each detection
    scores = logits.max(1)[0]
    
    # Find all detections that are above the confidence threshold
    high_conf_indices = torch.where(scores > conf)[0]

    # If no detections meet the threshold, fallback to using the single best one.
    # This guarantees we always have a target and a gradient can be computed.
    if high_conf_indices.numel() == 0:
        high_conf_indices = torch.argmax(scores).unsqueeze(0)

    # Further filter by the specified ratio
    num_to_keep = int(high_conf_indices.numel() * ratio)
    if num_to_keep == 0: # Ensure we keep at least one if any were found
        num_to_keep = 1
        
    top_indices = high_conf_indices[:num_to_keep]
    
    # Select the scores and boxes of our target detections
    target_scores = scores[top_indices]
    target_boxes = boxes[top_indices]

    # Calculate the loss, ensuring it's a tensor with a grad_fn
    loss = torch.tensor(0.0, device=logits.device)
    if output_type in ['class', 'all']:
        loss = loss + target_scores.sum()
    if output_type in ['box', 'all']:
        loss = loss + target_boxes.sum()
        
    return loss


class yolo_detect_target(torch.nn.Module):
    def __init__(self, output_type, conf, ratio, end2end) -> None:
        super().__init__()
        self.output_type = output_type
        self.conf = conf
        self.ratio = ratio
        self.end2end = end2end # Note: end2end logic is simplified in this version
    
    def forward(self, data):
        # `data` from the CAM library will be a list: [logits, boxes]
        logits, boxes = data
        return get_loss_from_detections(logits, boxes, self.output_type, self.conf, self.ratio)


class yolo_segment_target(yolo_detect_target):
    def forward(self, data):
        # Assuming data is [logits, boxes, masks]
        logits, boxes, masks = data
        loss = get_loss_from_detections(logits, boxes, self.output_type, self.conf, self.ratio)
        if self.output_type in ['segment', 'all']:
            loss = loss + masks.mean() # Add mask component to loss
        return loss


class yolo_pose_target(yolo_detect_target):
    def forward(self, data):
        # Assuming data is [logits, boxes, poses]
        logits, boxes, poses = data
        loss = get_loss_from_detections(logits, boxes, self.output_type, self.conf, self.ratio)
        if self.output_type in ['pose', 'all']:
            loss = loss + poses.mean() # Add pose component to loss
        return loss


class yolo_obb_target(yolo_detect_target):
    def forward(self, data):
        # Assuming data is [logits, boxes, angles]
        logits, boxes, angles = data
        loss = get_loss_from_detections(logits, boxes, self.output_type, self.conf, self.ratio)
        if self.output_type in ['obb', 'all']:
            loss = loss + angles.mean() # Add angle component to loss
        return loss


class yolo_classify_target(yolo_detect_target):
    def forward(self, data):
        # For classification, data is just the raw logits from the classifier
        return data.max()


