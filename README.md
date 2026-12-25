<img src="assets/banner.svg" width="100%" alt="PulseCheck. Can a small model spot heart disease?">

Move the sliders and watch a machine learning model change its mind about a heart, live.

![PulseCheck with a patient's details and the model's answer](assets/pulsecheck.png)

### How good is it?

| Tested on patients it had never seen | Score |
| :-- | :-- |
| Gets the answer right | **85%** |
| Finds the patients who have heart disease | **80%** |
| ROC AUC, where 1 is perfect and 0.5 is guessing | **0.92** |

These are averages from 10 fold cross validation repeated 10 times. You can check them yourself with `python model.py`.

### The bug that taught me the most

My first version from 2021 scored 90% and I was happy with it. When I came back to it, three things were wrong.

1. **The app mixed up men and women.** It sent 0 for male, while the data uses 1.
2. **Training and the app disagreed.** Training replaced every zero with an average, even where zero was a real answer. The app never did that.
3. **The 90% came from only 31 patients.** One lucky split can make any model look great.

The new version uses one pipeline for training and for the app, so they can't drift apart. The score is lower and I trust it a lot more.

### Run it

```bash
git clone https://github.com/coderprodigy/pulsecheck
cd pulsecheck
pip install -r requirements.txt
streamlit run app.py
```

**Built with** Python, scikit-learn, pandas and Streamlit.<br>
**Data** from the [Cleveland heart disease study](https://archive.ics.uci.edu/dataset/45/heart+disease), 302 patients after removing one duplicate. My first notebook is still here as `Heart_Analysis.ipynb`.

> This is a learning project and not medical advice. If you are worried about your heart, please talk to a doctor.

More of my work is at [dilreetsingh.netlify.app](https://dilreetsingh.netlify.app).
