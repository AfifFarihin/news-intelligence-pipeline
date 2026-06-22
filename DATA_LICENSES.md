# Data and Content Terms

## AG News

The supplied AG News archive states that the source collection is provided by
the academic community for research and other non-commercial activity. It
contains 120,000 training and 7,600 test records across World, Sports,
Business, and Sci/Tech.

The raw archive, extracted records, article text, and trained model weights are
not committed to this repository. Only aggregate metrics and synthetic test
fixtures are published.

Original benchmark citation:

> Xiang Zhang, Junbo Zhao, and Yann LeCun. Character-level Convolutional
> Networks for Text Classification. NeurIPS 2015.

## Live RSS Feeds

The default configuration references public BBC RSS endpoints. The pipeline
stores only feed metadata needed for the demonstration and does not retrieve
full article pages. Feed content remains owned and licensed by its publisher.
Users deploying this project must review each publisher's current terms and
replace or remove sources when necessary.

## Synthetic Fixtures

The XML fixtures under `tests/fixtures` are original synthetic examples
released under this repository's MIT license.
