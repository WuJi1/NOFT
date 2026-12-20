"""Original Prism caption conversion and COCO scoring functions."""
import json
import os
from collections import defaultdict

from pycocotools.coco import COCO
from pycocoevalcap.eval import COCOEvalCap


def create_coco_type(annotation_file, result_file, output_dir):
    results = [json.loads(line) for line in open(result_file)]

    pred_list = []
    total = len(results)
    right = 0
    coco_results = []
    image_id = 1
    for result in results:
        pred = result['text']

        coco_results.append({
            "image_id": int(image_id),
            "caption": pred
        })
        image_id += 1
    output_file = 'pred_coco_type.json'
    output_path = os.path.join(output_dir, output_file)
    with open(output_path, 'w') as f_out:
        json.dump(coco_results, f_out, indent=4)
    return output_path, total

def load_json(file_path):
    """Load a JSON file."""
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)

def merge_captions(pred_file, val_file, output_file):

    pred_data = load_json(pred_file)
    val_data = load_json(val_file)


    val_dict = defaultdict(list)
    for item in val_data['annotations']:
        val_dict[item['image_id']].append(item['caption'])


    merged_data = []
    for pred_item in pred_data:
        image_id = pred_item['image_id']
        pred_caption = pred_item['caption']


        gt_captions = val_dict.get(image_id, [])


        merged_data.append({
            "pred": pred_caption,
            "ground_truth": gt_captions
        })


    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(merged_data, f, indent=4, ensure_ascii=False)


def normalize_coco_annotation_file(annotation_file, output_dir=None):
    data = load_json(annotation_file)
    annotations = data.get("annotations") if isinstance(data, dict) else None
    if not isinstance(annotations, list):
        return annotation_file
    if all(not isinstance(ann, dict) or "category_id" in ann for ann in annotations):
        return annotation_file

    default_category_id = 1
    categories = data.get("categories")
    if isinstance(categories, list) and categories:
        first_category = categories[0]
        if isinstance(first_category, dict) and "id" in first_category:
            default_category_id = first_category["id"]

    normalized = dict(data)
    normalized["annotations"] = [
        {
            **ann,
            "category_id": ann.get("category_id", default_category_id),
        }
        if isinstance(ann, dict)
        else ann
        for ann in annotations
    ]
    out_dir = output_dir or os.path.dirname(annotation_file)
    os.makedirs(out_dir, exist_ok=True)
    output_file = os.path.join(out_dir, "_annotation_with_category_id.json")
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(normalized, f, ensure_ascii=False)
    return output_file


def eval_single(output_file, annotation_file, total, args):
    annotation_file = normalize_coco_annotation_file(annotation_file, getattr(args, "output_dir", None))
    coco = COCO(annotation_file)  # Ground truth JSON file
    coco_res = coco.loadRes(output_file)  # Prediction JSON file

    coco_eval = COCOEvalCap(coco, coco_res)

    coco_eval.evaluate()

    metrics_to_print = ["Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4", "METEOR", "ROUGE_L", "CIDEr"]
    results = []
    for metric, score in coco_eval.eval.items():
        if metric in metrics_to_print:
            score_percentage = score * 100.
            print(f"{metric}: {score_percentage:.2f}")
            results.append(score_percentage)


    print('Samples: {}\nAverage: {:.2f}%\n'.format(total, sum(results) / len(results)))

    if args.output_dir is not None:
        output_file = os.path.join(args.output_dir, 'Result.text')
        with open(output_file, 'w') as f:
            f.write('Samples: {}\nBleu_1: {:.2f}\nBleu_2: {:.2f}\nBleu_3: {:.2f}\nBleu_4: {:.2f}\nMETEOR: {:.2f}\nROUGE_L: {:.2f}\nCIDEr: {:.2f}\nAverage: {:.2f}\n'.format(
                total, results[0], results[1], results[2], results[3], results[4], results[5], results[6], sum(results) / len(results)))
