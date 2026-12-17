# Data

Neither dataset is redistributed here. Run `bash scripts/download_data.sh`, or download them by hand and place them like this:

```
data/
  PAMAP2_Dataset/Protocol/subject101.dat ... subject109.dat
  MHEALTHDATASET/mHealth_subject1.log ... mHealth_subject10.log
```

| Dataset | Source | Used here |
|---|---|---|
| PAMAP2 | https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring | 9 subjects (one client each), wrist unit (11 channels), 12 protocol activities, 50 Hz, windows of 256 |
| MHEALTH | https://archive.ics.uci.edu/dataset/319/mhealth+dataset | 10 subjects, 23 channels (chest acceleration, ECG, ankle, arm), 12 activities, 50 Hz, windows of 128 |

Any other folder can be passed with `--data-root`.
