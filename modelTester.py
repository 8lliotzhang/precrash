from catboost import CatBoostClassifier, Pool
import pandas as pd


if __name__ == "__main__": #this should NOT run!!!!
    bst = CatBoostClassifier()
    bst.load_model("outputs/catboost_v1+wday.cbm") #this model now includes wday in training

    cats = ["C_WDAY","C_MNTH", "C_HOUR", "C_RCFG", "C_WTHR", "C_RSUR", "C_RALN", "C_TRAF",
            "V_TYPE", "P_SEX", "P_PSN", "P_SAFE"]

    # Build one row as a dictionary → DataFrame
    row = {
        "C_WDAY": "1",
        "C_MNTH": "6",
        "C_HOUR": "19", #hour
        "C_RCFG": "4",
        "C_WTHR": "5", #weather
        "C_RSUR": "5", #road surface condition
        "C_RALN": "4", #alignment
        "C_TRAF": "18",
        "V_TYPE": "1",
        "P_SEX":  "M",
        "P_PSN":  "11",
        "P_SAFE": "1",
        "V_YEAR": 2017,
        "P_AGE":  18
    }

    new_data = pd.DataFrame([row])

    # Clean categoricals
    for c in cats:
        new_data[c] = new_data[c].astype(str).fillna("__MISSING__")

    # Clean numerics
    new_data["V_YEAR"] = pd.to_numeric(new_data["V_YEAR"], errors="coerce").fillna(-1)
    new_data["P_AGE"]  = pd.to_numeric(new_data["P_AGE"],  errors="coerce").fillna(-1)

    # Predict
    pool = Pool(new_data, cat_features=cats)
    proba = bst.predict_proba(pool)
    p_fatal = float(proba[0, 2])

    # Weighing factors

    # speed factors
    spd_current = 120
    spd_limit = 100
    spd_factor = (spd_current/spd_limit)**2 # because of kinetic energy

    # dist factors
    dist_braking = 65
    dist_current = 50
    dist_factor = (dist_braking/dist_current) # there is actually a braking dist formula we can use but idk how that acc would look

    day_hour_factor = 1.00

    if 1 <= int(row["C_WDAY"]) <= 5:
        if 0 <= int(row["C_HOUR"]) <= 5:
            day_hour_factor = 1.267
        elif 6 <= int(row["C_HOUR"]) <= 11:
            day_hour_factor = 0.841
        elif 12 <= int(row["C_HOUR"]) <= 17:
            day_hour_factor = 1.071
        elif 18 <= int(row["C_HOUR"]) <= 23:
            day_hour_factor = 1.206

    elif 6 <= int(row["C_WDAY"]) <= 7:
        if 0 <= int(row["C_HOUR"]) <= 5:
            day_hour_factor = 2.562
        elif 6 <= int(row["C_HOUR"]) <= 11:
            day_hour_factor = 0.594
        elif 12 <= int(row["C_HOUR"]) <= 17:
            day_hour_factor = 0.940
        elif 18 <= int(row["C_HOUR"]) <= 23:
            day_hour_factor = 1.249

    else:
        # weird! days didn't work! this... shouldn't be allowed? in the original input??
        # add 10% danger because this shouldn't be allowed.
        day_hour_factor = 1.10
        
        

    if int(row["C_WTHR"]) == 1:
        weather_factor = 1.00
    elif int(row["C_WTHR"]) == 3:
        weather_factor = 1.34
    elif int(row["C_WTHR"]) == 4:
        weather_factor = 2.31
    elif int(row["C_WTHR"]) == 5:
        weather_factor = 2.08
    elif int(row["C_WTHR"]) == 6:
        weather_factor = 1.53
    else:
        weather_factor = 1.10

    if int(row["C_RSUR"]) == 1:
        surface_factor = 1.00
    elif int(row["C_RSUR"]) == 2:
        surface_factor = 1.05
    elif int(row["C_RSUR"]) == 3:
        surface_factor = 2.62
    elif int(row["C_RSUR"]) == 4:
        surface_factor = 2.76
    elif int(row["C_RSUR"]) == 5:
        surface_factor = 1.03
    else:
        surface_factor = 1.10 


    wthr_surf_factor = max(weather_factor,surface_factor) # don't double-count.
    print("---WEATHER SURF DEBUG---")
    print(weather_factor)
    print(surface_factor)
    print(wthr_surf_factor)
    print("----------")
    ##### TODO change the above to actually match finnish conditional requirements!


    weigh_factor = dist_factor * spd_factor * wthr_surf_factor * day_hour_factor
    riskscore = p_fatal * weigh_factor



    print("P(fatality) =", round(p_fatal, 5))
    print("----------")
    print("Day-Hour Factor = ", round(day_hour_factor,5))
    print("Road-Weather Conditions Factor = ", round(wthr_surf_factor,5))
    print("Speed Factor = ", round(spd_factor, 5))
    print("Stopping Distance Factor =", round(dist_factor,5))
    print("----------")
    print("P(fatality) =", round(p_fatal, 5))
    print("Final Weigh Factor = ", round(weigh_factor, 5))
    print("Weighed Risk Score = ", round(riskscore, 5))


def Predict(wday, mnth, hour, rcfg, wthr, rsur, raln, traf, type, sex, psn, safe, year, age, spd, spd_lim, dist, stop_dist):

    model = CatBoostClassifier()
    model.load_model("outputs/catboost_v1+wday.cbm") #this model now includes wday in training

    cats = ["C_WDAY","C_MNTH", "C_HOUR", "C_RCFG", "C_WTHR", "C_RSUR", "C_RALN", "C_TRAF",
            "V_TYPE", "P_SEX", "P_PSN", "P_SAFE"]

    # Build one row as a dictionary → DataFrame
    row = {
        "C_WDAY": wday,
        "C_MNTH": mnth,
        "C_HOUR": hour, #hour
        "C_RCFG": rcfg,
        "C_WTHR": wthr, #weather
        "C_RSUR": rsur, #road surface condition
        "C_RALN": raln, #alignment
        "C_TRAF": traf,
        "V_TYPE": type,
        "P_SEX":  sex,
        "P_PSN":  psn,
        "P_SAFE": safe,
        "V_YEAR": year,
        "P_AGE":  age
    }

    new_data = pd.DataFrame([row])

    # Clean categoricals
    for c in cats:
        new_data[c] = new_data[c].astype(str).fillna("__MISSING__")

    # Clean numerics
    new_data["V_YEAR"] = pd.to_numeric(new_data["V_YEAR"], errors="coerce").fillna(-1)
    new_data["P_AGE"]  = pd.to_numeric(new_data["P_AGE"],  errors="coerce").fillna(-1)

    # Predict
    pool = Pool(new_data, cat_features=cats)
    proba = model.predict_proba(pool) #it does the prediction here
    p_fatal = float(proba[0, 2])

    #weighing

    if 1 <= int(row["C_WDAY"]) <= 5:
        if 0 <= int(row["C_HOUR"]) <= 5:
            day_hour_factor = 1.267
        elif 6 <= int(row["C_HOUR"]) <= 11:
            day_hour_factor = 0.841
        elif 12 <= int(row["C_HOUR"]) <= 17:
            day_hour_factor = 1.071
        elif 18 <= int(row["C_HOUR"]) <= 23:
            day_hour_factor = 1.206

    elif 6 <= int(row["C_WDAY"]) <= 7:
        if 0 <= int(row["C_HOUR"]) <= 5:
            day_hour_factor = 2.562
        elif 6 <= int(row["C_HOUR"]) <= 11:
            day_hour_factor = 0.594
        elif 12 <= int(row["C_HOUR"]) <= 17:
            day_hour_factor = 0.940
        elif 18 <= int(row["C_HOUR"]) <= 23:
            day_hour_factor = 1.249


    # speed factors
    spd_factor = (spd/spd_lim)**2 # because of kinetic energy
    # dist factors
    dist_factor = (stop_dist/dist) # there is actually a braking dist formula we can use but idk how that acc would look


    if int(row["C_WTHR"]) == 1:
        weather_factor = 1.00
    elif int(row["C_WTHR"]) == 3:
        weather_factor = 1.34
    elif int(row["C_WTHR"]) == 4:
        weather_factor = 2.31
    elif int(row["C_WTHR"]) == 5:
        weather_factor = 2.08
    elif int(row["C_WTHR"]) == 6:
        weather_factor = 1.53
    else:
        weather_factor = 1.10

    if int(row["C_RSUR"]) == 1:
        surface_factor = 1.00
    elif int(row["C_RSUR"]) == 2:
        surface_factor = 1.05
    elif int(row["C_RSUR"]) == 3:
        surface_factor = 2.62
    elif int(row["C_RSUR"]) == 4:
        surface_factor = 2.76
    elif int(row["C_RSUR"]) == 5:
        surface_factor = 1.03
    else:
        surface_factor = 1.10 

    wthr_surf_factor = max(weather_factor,surface_factor) # don't double-count.
    weigh_factor = dist_factor * spd_factor * wthr_surf_factor * day_hour_factor
    riskscore = p_fatal * weigh_factor

    print("P(fatality) =", round(p_fatal, 5))
    print("----------")
    print("Day-Hour Factor = ", round(day_hour_factor,5))
    print("Road-Weather Conditions Factor = ", round(wthr_surf_factor,5))
    print("Speed Factor = ", round(spd_factor, 5))
    print("Stopping Distance Factor =", round(dist_factor,5))
    print("----------")
    print("P(fatality) =", round(p_fatal, 5))
    print("Final Weigh Factor = ", round(weigh_factor, 5))
    print("Weighed Risk Score = ", round(riskscore, 5))
    return p_fatal, weigh_factor, riskscore