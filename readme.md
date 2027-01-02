# pre/crash
*dynamic risk determination for autonomous vehicles*

### Why?
Following ProjectX's 2026 theme of "What is Progress?", we chose to explore an aspect of self-driving vehicles which remains problematic to this day: accidents, or rather, how to avoid them. Our work bridges the gap between researchers developing full-feature crash severity prediction models, and engineers creating autonomous vehicle risk evaluation systems. Our project proposes an explainable, evidence-based, and lightweight risk model for further enhancing autonomous risk perception and vehicle behaviour adaptation.

We are building a model which can generate a risk value based on dynamic conditions such as time of day, weather, vehicle model, and road configuration. This risk value is intended to be used to adjust vehicle behaviour to minimize risks of collision and injury.

### How?
Our hybrid model combines a CatBoost model trained on *a priori* features of historical collisions from the 2019 NCDB dataset to determine probability of a fatality given crash information. This information is combined with instantaneous speed, distance, time, and weather factors to estimate the elevation in crash risk from baseline.

### Can I try?
Yep! Click [here](https://precrash.streamlit.app/)
### Hello I am a professor and I want to be your mentor
Too late we found one. (Thanks to Professor Yasser Hassan of Carleton University, without whom this project would not be possible.)
