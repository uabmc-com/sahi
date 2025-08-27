# examples/rfdetr_onnx_slicing.py
import cv2
import numpy as np
from sahi.predict import get_sliced_prediction, AutoDetectionModel
from sahi.utils.cv import visualize_object_predictions

model = AutoDetectionModel.from_pretrained(
    model_type="rfdetr_onnx",
    model_path="./demo/demo_data/rf-detr_medium/4/weights.onnx",
    class_names=["background_class83422", "UAV"],  # <-- your classes here
    confidence_threshold=0.25,
    providers=["CUDAExecutionProvider"],          # or ["CPUExecutionProvider"]
    input_size=640,
    resize_method="stretch",                      # or "letterbox"
    is_one_indexed=False,
    background_class_index=0,
    max_detections=300,
)

image = cv2.imread("./demo/demo_data/drone_test.jpg")
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

result = get_sliced_prediction(
    image,
    model,
    slice_height=640,
    slice_width=640,
    overlap_height_ratio=0.0,
    overlap_width_ratio=0.0,
    postprocess_match_threshold=0.5,   # SAHI merge params (tune as needed)
    postprocess_class_agnostic=True,
)

ops = result.object_prediction_list

print("type:", type(ops))                # should be <class 'list'>
print("len:", len(ops))                  # number of detections

if not ops:
    print("No detections.")
else:
    for i, op in enumerate(ops):
        # score
        score = getattr(getattr(op, "score", None), "value", None)
        # category id/name
        cat_id = getattr(getattr(op, "category", None), "id", None)
        cat_nm = getattr(getattr(op, "category", None), "name", None)
        # bbox (try to_xyxy() if available, otherwise fallback)
        bbox = None
        if hasattr(op, "bbox"):
            b = op.bbox
            if hasattr(b, "to_xyxy"):
                bbox = b.to_xyxy()
            elif hasattr(b, "to_voc_bbox"):
                bbox = b.to_voc_bbox()  # also XYXY
            else:
                bbox = getattr(b, "xyxy", None) or getattr(b, "bbox", None)

        print(f"[{i}] class={cat_nm} (id={cat_id}) score={score:.3f} bbox={np.round(bbox,1)}")

# `img_rgb` is the original full image in RGB (if you used cv2.imread, convert first)
vis = visualize_object_predictions(
    image=image_rgb,
    object_prediction_list=result.object_prediction_list,
    # hide_labels=True,  # optional
)
rgb = vis["image"] # RGB numpy array with drawings
bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
cv2.imshow("SAHI", bgr); cv2.waitKey(0)
