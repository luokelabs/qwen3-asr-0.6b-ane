#!/bin/bash
# Calibration and check recordings, from pinned Hugging Face revisions (several GB, into work/raw). Nothing here is redistributed.
#   Common Voice 17 zh-CN dev (CC0), ASCEND validation (CC BY-SA 4.0), FLEURS dev in 7 languages (CC BY 4.0)
cd "$(dirname "$0")/.."; R=${ASR_WORK:-work}/raw; mkdir -p "$R"; cd "$R" || exit 1; H=https://huggingface.co/datasets; bad=0
CV=$H/fsicoli/common_voice_17_0/resolve/8262c16bf297c87a9cd88c51997c4758ed7a8ba2; AS=$H/CAiRE/ASCEND/resolve/737e9800ae31be9932ba8464c80366559bd28424
FL=$H/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data
get() { [ -f "$1.ok" ] || { curl -fL --retry 8 --retry-all-errors -C - -sS -o "$1" "$2" && touch "$1.ok"; } || { echo "FAIL $1"; bad=1; }; }
get cv.tar $CV/audio/zh-CN/dev/zh-CN_dev_0.tar; get cv.tsv $CV/transcript/zh-CN/dev.tsv; get ascend.parquet $AS/main/validation-00000-of-00001.parquet
for l in en_us ja_jp ko_kr fr_fr de_de es_419 it_it; do get $l.tsv $FL/$l/dev.tsv; get $l.tar.gz $FL/$l/audio/dev.tar.gz; done
exit $bad
