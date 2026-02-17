import os
import shlex
import argparse


def q(value):
    return shlex.quote(str(value))


def build_supervised_train_command(
    train_main_command,
    featureextractor_arch,
    segmentationhead_arch,
    input_patch_size,
    dataset_name,
    background,
    num_classes,
    multiple_gpus,
    fe_pretrained_weights,
    sh_pretrained_weights,
    data_path,
    csv_path,
    experiment_mainpath,
    overall_projectname,
    experiment_name,
    task,
    domains,
    deeplaboutput_stride,
    deeplabbackbone,
    dino_patch_size,
    dino_checkpoint_key,
    dino_arch,
    dino_imagenet_pretrain,
    freeze_featureextractor,
    train_type,
    overlap_porcent,
    epochs,
    lr,
    optimizer,
    scheduler_type,
    weights,
    cost_function,
    runs,
    batch_size_per_gpu,
    training_iterations,
    validati_iterations,
    dist_url,
    val_freq,
    patience,
    num_workers,
    training_graphs,
):
    cmd = (
        "python " + q(train_main_command) + " "
        "--featureextractor_arch " + q(featureextractor_arch) + " "
        "--segmentationhead_arch " + q(segmentationhead_arch) + " "
        "--input_patch_size " + q(input_patch_size) + " "
        "--dataset_name " + q(dataset_name) + " "
        "--background " + q(background) + " "
        "--num_classes " + q(num_classes) + " "
        "--multiple_gpus " + q(multiple_gpus) + " "
        "--fe_pretrained_weights " + q(fe_pretrained_weights) + " "
        "--sh_pretrained_weights " + q(sh_pretrained_weights) + " "
        "--data_path " + q(data_path) + " "
        "--csv_path " + q(csv_path) + " "
        "--experiment_mainpath " + q(experiment_mainpath) + " "
        "--overall_projectname " + q(overall_projectname) + " "
        "--experiment_name " + q(experiment_name) + " "
        "--task " + q(task) + " "
        "--domains " + q(domains) + " "
        "--deeplaboutput_stride " + q(deeplaboutput_stride) + " "
        "--deeplabbackbone " + q(deeplabbackbone) + " "
        "--dino_patch_size " + q(dino_patch_size) + " "
        "--dino_checkpoint_key " + q(dino_checkpoint_key) + " "
        "--dino_arch " + q(dino_arch) + " "
        "--dino_imagenet_pretrain " + q(dino_imagenet_pretrain) + " "
        "--freeze_featureextractor " + q(freeze_featureextractor) + " "
        "--train_type " + q(train_type) + " "
        "--overlap_porcent " + q(overlap_porcent) + " "
        "--epochs " + q(epochs) + " "
        "--lr " + q(lr) + " "
        "--optimizer " + q(optimizer) + " "
        "--scheduler_type " + q(scheduler_type) + " "
        "--weights " + q(weights) + " "
        "--cost_function " + q(cost_function) + " "
        "--runs " + q(runs) + " "
        "--batch_size_per_gpu " + q(batch_size_per_gpu) + " "
        "--training_iterations " + q(training_iterations) + " "
        "--validati_iterations " + q(validati_iterations) + " "
        "--dist_url " + q(dist_url) + " "
        "--val_freq " + q(val_freq) + " "
        "--patience " + q(patience) + " "
        "--num_workers " + q(num_workers) + " "
        "--phase train "
        "--training_graphs " + q(training_graphs)
    )
    return cmd


def build_ssl_pretrain_command(
    ssl_main_command,
    data_path,
    experiment_mainpath,
    overall_projectname,
    experiment_name,
    epochs,
    batch_size,
    num_workers,
    input_patch_size,
    dino_patch_size,
    dino_arch,
):
    return (
        "python " + q(ssl_main_command) + " "
        "--data_path " + q(data_path) + " "
        "--experiment_mainpath " + q(experiment_mainpath) + " "
        "--overall_projectname " + q(overall_projectname) + " "
        "--experiment_name " + q(experiment_name) + " "
        "--epochs " + q(epochs) + " "
        "--batch_size " + q(batch_size) + " "
        "--num_workers " + q(num_workers) + " "
        "--input_patch_size " + q(input_patch_size) + " "
        "--dino_patch_size " + q(dino_patch_size) + " "
        "--dino_arch " + q(dino_arch)
    )


parser = argparse.ArgumentParser(description="")
parser.add_argument("--running_in", type=str, default="localpc", help="Set the environment where the experiment will run")
parser.add_argument("--tasks", type=str, default="getmetrics", help="Comma-separated operations to execute")
parser.add_argument("--experiment_names", type=str, default="DEFORESTATION_DETECTION_P", help="Defines the experiment name")

# SSL pretraining stage
parser.add_argument("--ssl_epochs", type=int, default=15, help="Epochs for SSL pretraining stage")
parser.add_argument("--ssl_domain", type=str, default="RO", help="Domain used for SSL stage (Amazon)")
parser.add_argument("--ssl_batch_size", type=int, default=32, help="Batch size for SSL pretraining")
parser.add_argument("--ssl_dino_arch", type=str, default="vit_base", help="ViT architecture for SSL pretraining")

# Fine-tuning stage
parser.add_argument("--finetune_epochs", type=int, default=50, help="Epochs for supervised fine-tuning stage")
parser.add_argument("--finetune_domain", type=str, default="MA", help="Domain used for fine-tuning stage (Cerrado)")
parser.add_argument("--finetune_fe_weights", type=str, default="None", help="Optional feature extractor weights for fine-tuning")
parser.add_argument("--finetune_featureextractor_arch", type=str, default="dino", help="Feature extractor architecture for fine-tuning")
parser.add_argument("--finetune_segmentationhead_arch", type=str, default="unetr", help="Segmentation head architecture for fine-tuning")
parser.add_argument("--finetune_dino_arch", type=str, default="vit_base", help="DINO backbone architecture for fine-tuning")

args = parser.parse_args()
print(args)

schedule = []
tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]

if args.running_in == "localpc":
    TRAIN_MAIN_COMMAND = "./Deforestation_Detection/train.py"
    TEST_MAIN_COMMAND = "./Deforestation_Detection/test.py"
    GETMETRICS_MAIN_COMMAND = "./Deforestation_Detection/get_metrics.py"
    SSL_MAIN_COMMAND = "./Deforestation_Detection/ssl_pretrain.py"
    EXPERIMENT_MAINPATH = "./EXPERIMENTS/"
    CSVFILE_PATH = "None"
    DATA_PATH = "./DATA/"


# Baseline/default options used by legacy train/test/getmetrics tasks.
FEATUREEXTRACTOR_ARCH = "vnet"
SEGMENTATIONHEAD_ARCH = "None"
INPUT_PATCH_SIZE = "128"
DATASET_NAME = "deforestation"
BACKGROUND = "True"
NUM_CLASSES = "2"
MULTIPLE_GPUS = "False"
FE_PRETRAINED_WEIGHTS = "None"
SH_PRETRAINED_WEIGHTS = "None"
OVERAL_PROJECTNAME = "/PROVE"
EXPERIMENT_NAME = "/" + args.experiment_names + "/"
TASK = "deforestation_classifier"
DOMAINS = args.finetune_domain
DEEPLABOUTPUT_STRIDE = "16"
DEEPLABBACKBONE = "resnet"
DINO_PATCH_SIZE = "16"
DINO_CHECKPOINT_KEY = "teacher"
DINO_ARCH = "vit_base"
IMAGENET_PRETRAIN = "True"
FREEZE_FEATUREEXTRACTOR = "False"
TRAIN_TYPE = "sliding_windows"
TRAIN_OVERLAP_PORCENT = "0.95"
LEARNING_RATE = "0.0001"
OPTIMIZER = "adam"
WEIGHTS = "manual"
SCHEDULER_TYPE = "cosine"
COST_FUNCTION = "cross_entropy"
RUNS = "1"
TRAIN_BATCH_SIZE = "32"
TRAINING_ITERATIONS = "0"
VALIDITI_ITERATIONS = "0"
DIST_URL = "env://"
VAL_FREQ = "1"
PATIENCE = "20"
NUM_WORKERS = "6"
TRAINING_GRAPHS = "True"

# Test options
TEST_TYPE = "sliding_windows"
CROP_TYPE = "None"
TEST_OVERLAP_PORCENT = "0.55"
PROCEDURE = "non_overlapped_center"
TEST_BATCH_SIZE = "1"

ssl_experiment_name = "/" + args.experiment_names + "_SSL/"
finetune_experiment_name = "/" + args.experiment_names + "_FINETUNE/"
auto_finetune_weights = os.path.join(
    EXPERIMENT_MAINPATH,
    OVERAL_PROJECTNAME.strip("/"),
    (args.experiment_names + "_SSL"),
    "checkpoints",
    "ssl_teacher_last.pth",
)
finetune_fe_weights = args.finetune_fe_weights
if finetune_fe_weights == "None":
    finetune_fe_weights = auto_finetune_weights

if "train" in tasks:
    schedule.append(
        build_supervised_train_command(
            train_main_command=TRAIN_MAIN_COMMAND,
            featureextractor_arch=FEATUREEXTRACTOR_ARCH,
            segmentationhead_arch=SEGMENTATIONHEAD_ARCH,
            input_patch_size=INPUT_PATCH_SIZE,
            dataset_name=DATASET_NAME,
            background=BACKGROUND,
            num_classes=NUM_CLASSES,
            multiple_gpus=MULTIPLE_GPUS,
            fe_pretrained_weights=FE_PRETRAINED_WEIGHTS,
            sh_pretrained_weights=SH_PRETRAINED_WEIGHTS,
            data_path=DATA_PATH,
            csv_path=CSVFILE_PATH,
            experiment_mainpath=EXPERIMENT_MAINPATH,
            overall_projectname=OVERAL_PROJECTNAME,
            experiment_name=EXPERIMENT_NAME,
            task=TASK,
            domains=DOMAINS,
            deeplaboutput_stride=DEEPLABOUTPUT_STRIDE,
            deeplabbackbone=DEEPLABBACKBONE,
            dino_patch_size=DINO_PATCH_SIZE,
            dino_checkpoint_key=DINO_CHECKPOINT_KEY,
            dino_arch=DINO_ARCH,
            dino_imagenet_pretrain=IMAGENET_PRETRAIN,
            freeze_featureextractor=FREEZE_FEATUREEXTRACTOR,
            train_type=TRAIN_TYPE,
            overlap_porcent=TRAIN_OVERLAP_PORCENT,
            epochs=args.finetune_epochs,
            lr=LEARNING_RATE,
            optimizer=OPTIMIZER,
            scheduler_type=SCHEDULER_TYPE,
            weights=WEIGHTS,
            cost_function=COST_FUNCTION,
            runs=RUNS,
            batch_size_per_gpu=TRAIN_BATCH_SIZE,
            training_iterations=TRAINING_ITERATIONS,
            validati_iterations=VALIDITI_ITERATIONS,
            dist_url=DIST_URL,
            val_freq=VAL_FREQ,
            patience=PATIENCE,
            num_workers=NUM_WORKERS,
            training_graphs=TRAINING_GRAPHS,
        )
    )

if "ssl_pretrain" in tasks or "ssl_train" in tasks:
    if args.ssl_domain != "RO":
        print("Warning: ssl_pretrain currently uses Amazon RO files from DATA/AMAZON/IMAGES.")
    schedule.append(
        build_ssl_pretrain_command(
            ssl_main_command=SSL_MAIN_COMMAND,
            data_path=DATA_PATH,
            experiment_mainpath=EXPERIMENT_MAINPATH,
            overall_projectname=OVERAL_PROJECTNAME,
            experiment_name=ssl_experiment_name,
            epochs=args.ssl_epochs,
            batch_size=args.ssl_batch_size,
            num_workers=NUM_WORKERS,
            input_patch_size=INPUT_PATCH_SIZE,
            dino_patch_size=DINO_PATCH_SIZE,
            dino_arch=args.ssl_dino_arch,
        )
    )

if "finetune_train" in tasks:
    schedule.append(
        build_supervised_train_command(
            train_main_command=TRAIN_MAIN_COMMAND,
            featureextractor_arch=args.finetune_featureextractor_arch,
            segmentationhead_arch=args.finetune_segmentationhead_arch,
            input_patch_size=INPUT_PATCH_SIZE,
            dataset_name=DATASET_NAME,
            background=BACKGROUND,
            num_classes=NUM_CLASSES,
            multiple_gpus=MULTIPLE_GPUS,
            fe_pretrained_weights=finetune_fe_weights,
            sh_pretrained_weights=SH_PRETRAINED_WEIGHTS,
            data_path=DATA_PATH,
            csv_path=CSVFILE_PATH,
            experiment_mainpath=EXPERIMENT_MAINPATH,
            overall_projectname=OVERAL_PROJECTNAME,
            experiment_name=finetune_experiment_name,
            task=TASK,
            domains=args.finetune_domain,
            deeplaboutput_stride=DEEPLABOUTPUT_STRIDE,
            deeplabbackbone=DEEPLABBACKBONE,
            dino_patch_size=DINO_PATCH_SIZE,
            dino_checkpoint_key=DINO_CHECKPOINT_KEY,
            dino_arch=args.finetune_dino_arch,
            dino_imagenet_pretrain="False",
            freeze_featureextractor="False",
            train_type=TRAIN_TYPE,
            overlap_porcent=TRAIN_OVERLAP_PORCENT,
            epochs=args.finetune_epochs,
            lr=LEARNING_RATE,
            optimizer=OPTIMIZER,
            scheduler_type=SCHEDULER_TYPE,
            weights=WEIGHTS,
            cost_function=COST_FUNCTION,
            runs=RUNS,
            batch_size_per_gpu=TRAIN_BATCH_SIZE,
            training_iterations=TRAINING_ITERATIONS,
            validati_iterations=VALIDITI_ITERATIONS,
            dist_url=DIST_URL,
            val_freq=VAL_FREQ,
            patience=PATIENCE,
            num_workers=NUM_WORKERS,
            training_graphs=TRAINING_GRAPHS,
        )
    )

if "test" in tasks:
    schedule.append(
        "python " + q(TEST_MAIN_COMMAND) + " "
        "--featureextractor_arch " + q(FEATUREEXTRACTOR_ARCH) + " "
        "--segmentationhead_arch " + q(SEGMENTATIONHEAD_ARCH) + " "
        "--input_patch_size " + q(INPUT_PATCH_SIZE) + " "
        "--dataset_name " + q(DATASET_NAME) + " "
        "--background " + q(BACKGROUND) + " "
        "--num_classes " + q(NUM_CLASSES) + " "
        "--multiple_gpus " + q(MULTIPLE_GPUS) + " "
        "--fe_pretrained_weights " + q(FE_PRETRAINED_WEIGHTS) + " "
        "--sh_pretrained_weights " + q(SH_PRETRAINED_WEIGHTS) + " "
        "--data_path " + q(DATA_PATH) + " "
        "--csv_path " + q(CSVFILE_PATH) + " "
        "--experiment_mainpath " + q(EXPERIMENT_MAINPATH) + " "
        "--overall_projectname " + q(OVERAL_PROJECTNAME) + " "
        "--experiment_name " + q(EXPERIMENT_NAME) + " "
        "--task " + q(TASK) + " "
        "--domains " + q(DOMAINS) + " "
        "--deeplaboutput_stride " + q(DEEPLABOUTPUT_STRIDE) + " "
        "--deeplabbackbone " + q(DEEPLABBACKBONE) + " "
        "--dino_patch_size " + q(DINO_PATCH_SIZE) + " "
        "--dino_checkpoint_key " + q(DINO_CHECKPOINT_KEY) + " "
        "--dino_arch " + q(DINO_ARCH) + " "
        "--dino_imagenet_pretrain " + q(IMAGENET_PRETRAIN) + " "
        "--freeze_featureextractor " + q(FREEZE_FEATUREEXTRACTOR) + " "
        "--eval_type " + q(TEST_TYPE) + " "
        "--loader_crop " + q(CROP_TYPE) + " "
        "--overlap_porcent " + q(TEST_OVERLAP_PORCENT) + " "
        "--procedure " + q(PROCEDURE) + " "
        "--batch_size_per_gpu " + q(TEST_BATCH_SIZE) + " "
        "--dist_url " + q(DIST_URL) + " "
        "--phase test"
    )

if "getmetrics" in tasks:
    schedule.append(
        "python " + q(GETMETRICS_MAIN_COMMAND) + " "
        "--featureextractor_arch " + q(FEATUREEXTRACTOR_ARCH) + " "
        "--segmentationhead_arch " + q(SEGMENTATIONHEAD_ARCH) + " "
        "--input_patch_size " + q(INPUT_PATCH_SIZE) + " "
        "--dataset_name " + q(DATASET_NAME) + " "
        "--background " + q(BACKGROUND) + " "
        "--num_classes " + q(NUM_CLASSES) + " "
        "--multiple_gpus " + q(MULTIPLE_GPUS) + " "
        "--fe_pretrained_weights " + q(FE_PRETRAINED_WEIGHTS) + " "
        "--sh_pretrained_weights " + q(SH_PRETRAINED_WEIGHTS) + " "
        "--data_path " + q(DATA_PATH) + " "
        "--csv_path " + q(CSVFILE_PATH) + " "
        "--experiment_mainpath " + q(EXPERIMENT_MAINPATH) + " "
        "--overall_projectname " + q(OVERAL_PROJECTNAME) + " "
        "--experiment_name " + q(EXPERIMENT_NAME) + " "
        "--task " + q(TASK) + " "
        "--domains " + q(DOMAINS) + " "
        "--eval_type " + q(TEST_TYPE) + " "
        "--loader_crop " + q(CROP_TYPE) + " "
        "--overlap_porcent " + q(TEST_OVERLAP_PORCENT) + " "
        "--procedure " + q(PROCEDURE) + " "
        "--batch_size_per_gpu " + q(TEST_BATCH_SIZE)
    )

for cmd in schedule:
    print(f"\n[execute.py] Running:\n{cmd}\n")
    code = os.system(cmd)
    if code != 0:
        raise RuntimeError(f"Command failed with exit code {code}: {cmd}")
