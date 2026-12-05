"""Чтение и агрегация таблиц Home Credit на уровне заявки."""

import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLIENT = "sk_id_curr"
MONEY = ["amt_income_total", "amt_credit", "amt_annuity", "amt_goods_price"]
APPLICATION = MONEY + [
    "days_birth",
    "days_employed",
    "days_id_publish",
    "days_registration",
    "days_last_phone_change",
    "cnt_children",
    "cnt_fam_members",
    "region_population_relative",
    "region_rating_client_w_city",
    "ext_source_1",
    "ext_source_2",
    "ext_source_3",
    "name_contract_type",
    "name_income_type",
    "name_education_type",
    "name_housing_type",
    "name_family_status",
    "flag_own_car",
    "flag_own_realty",
]
COUNTS = [
    "bureau_count",
    "bureau_months",
    "previous_count",
    "pos_months",
    "installment_count",
    "card_months",
]


def home_directory():
    explicit = os.environ.get("HOME_CREDIT_DIR")
    if explicit:
        return Path(explicit).expanduser()
    path = ROOT / "data/home_credit"
    if (path / "application_train.csv").is_file():
        return path
    raise FileNotFoundError(
        "Поместите CSV в data/home_credit или укажите HOME_CREDIT_DIR."
    )


def credit_source(name):
    folder = home_directory()
    path = folder / f"{name}.csv"
    if path.exists():
        return path
    aliases = {
        "prev_application": "previous_application.csv",
        "pos_cash_balance": "POS_CASH_balance.csv",
    }
    return folder / aliases.get(name, path.name)


def read_credit(name, columns=None):
    path = credit_source(name)
    header = pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns
    selected = None if columns is None else [x for x in header if x.lower() in columns]
    frame = pd.read_csv(path, usecols=selected, low_memory=False)
    return frame.rename(columns=str.lower)


def ratio(numerator, denominator):
    return numerator.div(denominator.where(denominator > 0))


def credit_features():
    app = read_credit("application_train", [CLIENT, "target", *APPLICATION])
    if not app[CLIENT].is_unique:
        raise ValueError("Повторяющийся идентификатор заявки Home Credit.")
    app = app.set_index(CLIENT)

    bureau = read_credit(
        "bureau",
        [CLIENT, "sk_id_bureau", "days_credit", "credit_active", "amt_credit_sum_debt"],
    )
    bureau = bureau.loc[bureau["days_credit"].le(0)].copy()
    bureau["active"] = bureau["credit_active"].eq("Active")
    bureau["active_debt"] = bureau["amt_credit_sum_debt"].where(bureau["active"], 0)
    bureau_stats = bureau.groupby(CLIENT).agg(
        bureau_count=("sk_id_bureau", "size"),
        active_credit_share=("active", "mean"),
        bureau_debt=("active_debt", "sum"),
    )
    app = app.join(bureau_stats, validate="one_to_one")
    app["bureau_debt_income"] = ratio(app.pop("bureau_debt"), app["amt_income_total"])

    balance = read_credit(
        "bureau_balance", ["sk_id_bureau", "months_balance", "status"]
    )
    balance = balance.loc[balance["months_balance"].le(0)].copy()
    overdue = balance["status"].map(
        {"0": 0, "C": 0, **{str(i): i for i in range(1, 6)}}
    )
    balance["overdue"] = overdue
    balance["recent"] = overdue.where(balance["months_balance"].ge(-5))
    balance_stats = balance.groupby("sk_id_bureau").agg(
        bureau_months=("months_balance", "size"),
        bureau_overdue=("overdue", "max"),
        bureau_recent_overdue=("recent", "max"),
    )
    del balance
    balance_stats = bureau[[CLIENT, "sk_id_bureau"]].join(
        balance_stats, on="sk_id_bureau", validate="many_to_one"
    )
    app = app.join(
        balance_stats.groupby(CLIENT).agg(
            bureau_months=("bureau_months", "sum"),
            bureau_overdue=("bureau_overdue", "max"),
            bureau_recent_overdue=("bureau_recent_overdue", "max"),
        ),
        validate="one_to_one",
    )

    prev = read_credit(
        "prev_application", [CLIENT, "days_decision", "name_contract_status"]
    )
    prev = prev.loc[prev["days_decision"].le(0)].copy()
    prev["refused"] = prev["name_contract_status"].eq("Refused")
    app = app.join(
        prev.groupby(CLIENT).agg(
            previous_count=("days_decision", "size"),
            refused_share=("refused", "mean"),
        ),
        validate="one_to_one",
    )

    pos = read_credit("pos_cash_balance", [CLIENT, "months_balance", "sk_dpd_def"])
    pos = pos.loc[pos["months_balance"].le(0)].copy()
    pos["late"] = pos["sk_dpd_def"].gt(0).where(pos["sk_dpd_def"].notna())
    pos["late"] = pd.to_numeric(pos["late"])
    app = app.join(
        pos.groupby(CLIENT).agg(
            pos_months=("months_balance", "size"),
            pos_late_share=("late", "mean"),
        ),
        validate="one_to_one",
    )
    del pos

    payments = read_credit(
        "installments_payments",
        [
            CLIENT,
            "days_instalment",
            "days_entry_payment",
        ],
    )
    payments = payments.loc[
        payments["days_instalment"].le(0) & payments["days_entry_payment"].le(0)
    ].copy()
    payments["late"] = payments["days_entry_payment"].gt(payments["days_instalment"])
    app = app.join(
        payments.groupby(CLIENT).agg(
            installment_count=("days_instalment", "size"),
            installment_late_share=("late", "mean"),
        ),
        validate="one_to_one",
    )
    del payments

    cards = read_credit(
        "credit_card_balance",
        [
            CLIENT,
            "months_balance",
            "amt_balance",
            "amt_credit_limit_actual",
        ],
    )
    cards = cards.loc[cards["months_balance"].le(0)].copy()
    cards["utilization"] = ratio(cards["amt_balance"], cards["amt_credit_limit_actual"])
    app = app.join(
        cards.groupby(CLIENT).agg(
            card_months=("months_balance", "size"),
            card_utilization=("utilization", "mean"),
        ),
        validate="one_to_one",
    )
    app[COUNTS] = app[COUNTS].fillna(0)
    return app.replace([np.inf, -np.inf], np.nan)
