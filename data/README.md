# Data

This project runs on the **RealTravel** benchmark, which extends
[TravelPlanner](https://arxiv.org/abs/2402.01622) with real user reviews and POI
metadata from the Google Local dataset (1,000 test / 155 validation queries,
77 US cities).

The dataset is **not redistributed here**. It belongs to its authors and contains
real users' reviews. Obtain it from its original source, then place it at the
repository root so the layout matches `src/config.py`:

```
database/
  accommodations/clean_accommodations_2022.csv
  attractions/attractions.csv
  background/citySet_with_states.txt
  restaurants/clean_restaurant_2022.csv
data_process/
  queries-with-preference.jsonl
  test_user_ids.csv
  valid_user_ids.csv
  1-user_data_process/profiles.jsonl
  2-poi_data_process/summary.jsonl
```

Both folders are git-ignored.

### Citation

```bibtex
@misc{xie2024travelplanner,
  title  = {TravelPlanner: A Benchmark for Real-World Planning with Language Agents},
  author = {Xie, Jian and Zhang, Kai and Chen, Jiangjie and Zhu, Tinghui and Lou, Renze and Tian, Yuandong and Xiao, Yanghua and Su, Yu},
  year   = {2024}, eprint = {2402.01622}, archivePrefix = {arXiv}
}
@inproceedings{yan2023personalized,
  title     = {Personalized Showcases: Generating Multi-Modal Explanations for Recommendations},
  author    = {Yan, An and He, Zhankui and Li, Jiacheng and Zhang, Tianyang and McAuley, Julian},
  booktitle = {SIGIR}, year = {2023}
}
```
