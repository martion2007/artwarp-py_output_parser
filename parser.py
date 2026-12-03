import os
import sys
from pathlib import Path

dir = sys.argv[1]

output = {}
import json, pickle
import numpy as np
import pandas as pd

def pkl_to_json(pkl_path, json_path=None, indent=2):
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    def clean(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        return o

    data = clean(data)
    json_path = json_path or str(pkl_path).rsplit(".", 1)[0] + ".json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False, default=str)
    return data

if os.path.exists(dir):
    directory = Path(dir)

    for path in directory.glob("*.pkl"):
        with open(path, "rb") as f:
            data = pickle.load(f)

            if data.get("network_parameters"):
                network_parameters = data.get("network_parameters")
                output["network_parameters"] = {
                    "vigilance": network_parameters.get("vigilance"),
                    "learning_rate": network_parameters.get("learning_rate"),
                    "bias": network_parameters.get("bias"),
                    "max_num_categories": network_parameters.get("max_categories"),
                    "max_num_iterations": network_parameters.get("max_iterations"),
                    "warp_factor_level": network_parameters.get("warp_factor_level"),
                    "random_seed": network_parameters.get("random_seed"),
                    "randomise_sample_order": network_parameters.get("randomize_sample_order"),
                    "compare_warped": network_parameters.get("compare_warped"),
                    "recat_single_whistle_categories": network_parameters.get("recat_single_categories"),
                    "deprioritise_lone_categories_search": network_parameters.get("deprioritize_lone_category_search"),
                    "purge_empty_categories": network_parameters.get("purge_empty_categories"),
                }
            else:
                output = {}

            if data.get("data_parameters"):
                data_parameters = data.get("data_parameters")
                output["data_parameters"] = {
                    "tempres": data_parameters.get("tempres"),
                    "resample": data_parameters.get("resample"),
                    "sample_interval": data_parameters.get("sample_interval"),
                    "max_contour_length": data_parameters.get("max_contour_length")
                }

            output["summary"] = {
                "version": data["version"],
                "num_categories": data["num_categories"],
                "num_iterations": data["num_iterations"],
                "converged": data["converged"],
                "training_time": data["training_time"]
            }

            output["iteration_history"] = data["iteration_history"]

            output["categories"] = {
                str(cat_num): {"contour_names": contours, "reference_contour": None} for cat_num,contours in data["category_parent_names"].items()
            }

            output["contours"] = {}

            for i,j in enumerate(data["contour_names"]):
                output["contours"][j] = {
                    "name": j,
                    "contour_data": None,
                    "tempres": None,
                    "category_num": int(data["categories"][i]),
                    "match": int(data["matches"][i])
                    }

            print(output)
            target = directory / "reference_contours"
            if target.is_dir():
                for file in target.iterdir():
                    if file.is_file():
                        arr = []
                        if (file.stem == "metadata"): 
                            pass
                        elif (file.suffix == ".xlsx"):
                            arr = pd.read_excel(file, header=None).values.flatten().tolist()
                        elif (file.suffix == ".csv"):
                            arr = pd.read_csv(file, header=None).values.flatten().tolist()

                        if arr != []:
                            category_number = str(int(file.stem.split("_")[1])-1)
                            output["categories"][category_number]["reference_contour"] = arr

            else:
                print("Couldn't find reference contours")
        
    with open(os.path.join(directory, "output.json"), "w") as f:
        json.dump(output, f, indent=2)
else:
    print("Could not find output folder")
