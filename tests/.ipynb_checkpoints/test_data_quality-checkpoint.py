"""
MarginIQ — Data Quality Unit Tests
Run with: pytest tests/ -v
These tests are the production-grade replacement for the NB1 audit log.
"""

import pytest
import pandas as pd
import numpy as np
import os


# ── Fixtures ───────────────────────────────────────────────────────────
@pytest.fixture(scope='module')
def clean_df():
    path = 'data/clean/orders_clean.parquet'
    assert os.path.exists(path), f'Clean data not found at {path}'
    return pd.read_parquet(path)

@pytest.fixture(scope='module')
def order_scores():
    path = 'data/predictions/order_scores.parquet'
    assert os.path.exists(path), f'Order scores not found at {path}'
    return pd.read_parquet(path)

@pytest.fixture(scope='module')
def customer_feat():
    path = 'data/features/customer_features.parquet'
    assert os.path.exists(path), f'Customer features not found at {path}'
    return pd.read_parquet(path)


# ══════════════════════════════════════════════════════════════════════
# NB1 — DATA QUALITY TESTS
# ══════════════════════════════════════════════════════════════════════

class TestSchemaIntegrity:

    def test_expected_columns_present(self, clean_df):
        required = [
            'row_id','order_id','order_date','ship_date',
            'customer_id','product_id','sales','quantity',
            'discount','profit','margin_pct','region',
            'category','sub_category','segment',
            'ship_lag','is_loss','is_outlier',
        ]
        missing = [c for c in required if c not in clean_df.columns]
        assert missing == [], f'Missing columns: {missing}'

    def test_row_count_in_expected_range(self, clean_df):
        assert 9000 <= len(clean_df) <= 11000, \
            f'Unexpected row count: {len(clean_df)}'

    def test_no_null_values_in_key_columns(self, clean_df):
        key_cols = ['sales','profit','discount','quantity',
                    'customer_id','product_id','order_date']
        for col in key_cols:
            n_null = clean_df[col].isnull().sum()
            assert n_null == 0, f'{col} has {n_null} null values'

    def test_order_date_is_datetime(self, clean_df):
        assert pd.api.types.is_datetime64_any_dtype(
            pd.to_datetime(clean_df['order_date'])
        )

    def test_date_range_is_valid(self, clean_df):
        df = clean_df.copy()
        df['order_date'] = pd.to_datetime(df['order_date'])
        assert df['order_date'].min().year >= 2014
        assert df['order_date'].max().year <= 2018


class TestBusinessRules:

    def test_discount_within_bounds(self, clean_df):
        bad = ((clean_df['discount'] < 0) |
               (clean_df['discount'] > 1)).sum()
        assert bad == 0, f'{bad} rows have discount outside [0,1]'

    def test_quantity_positive(self, clean_df):
        bad = (clean_df['quantity'] <= 0).sum()
        assert bad == 0, f'{bad} rows have quantity <= 0'

    def test_sales_positive(self, clean_df):
        bad = (clean_df['sales'] <= 0).sum()
        assert bad == 0, f'{bad} rows have sales <= 0'

    def test_price_equals_sales_over_quantity(self, clean_df):
        tol  = 0.01
        diff = abs(clean_df['sales'] / clean_df['quantity'] - clean_df['price'])
        bad  = (diff > tol).sum()
        assert bad == 0, f'{bad} rows where price != sales/quantity'

    def test_margin_pct_derivation(self, clean_df):
        tol  = 0.01
        recalc = clean_df['profit'] / clean_df['sales']
        diff   = abs(recalc - clean_df['margin_pct'])
        bad    = (diff > tol).sum()
        assert bad == 0, f'{bad} rows where margin_pct != profit/sales'

    def test_is_loss_flag_consistent(self, clean_df):
        mismatch = (
            ((clean_df['profit'] < 0) & (clean_df['is_loss'] == 0)) |
            ((clean_df['profit'] >= 0) & (clean_df['is_loss'] == 1))
        ).sum()
        assert mismatch == 0, \
            f'{mismatch} rows where is_loss flag is inconsistent with profit'

    def test_ship_date_after_order_date(self, clean_df):
        df = clean_df.copy()
        df['order_date'] = pd.to_datetime(df['order_date'])
        df['ship_date']  = pd.to_datetime(df['ship_date'])
        bad = (df['ship_date'] < df['order_date']).sum()
        assert bad == 0, f'{bad} rows where ship_date < order_date'

    def test_postal_code_is_5_digits(self, clean_df):
        bad = (clean_df['postal_code'].astype(str).str.len() != 5).sum()
        assert bad == 0, f'{bad} postal codes are not 5 digits'

    def test_segment_values_valid(self, clean_df):
        valid = {'Consumer','Corporate','Home Office'}
        found = set(clean_df['segment'].unique())
        invalid = found - valid
        assert invalid == set(), f'Unexpected segment values: {invalid}'

    def test_region_values_valid(self, clean_df):
        valid = {'West','East','Central','South'}
        found = set(clean_df['region'].unique())
        invalid = found - valid
        assert invalid == set(), f'Unexpected region values: {invalid}'


class TestModelOutputs:

    def test_loss_risk_score_between_0_and_1(self, order_scores):
        bad = ((order_scores['loss_risk_score'] < 0) |
               (order_scores['loss_risk_score'] > 1)).sum()
        assert bad == 0, f'{bad} loss_risk_score values outside [0,1]'

    def test_loss_flag_is_binary(self, order_scores):
        unique_vals = set(order_scores['loss_flag_35'].unique())
        assert unique_vals.issubset({0, 1}), \
            f'loss_flag_35 has non-binary values: {unique_vals}'

    def test_score_row_count_matches_source(self, order_scores):
        assert 9000 <= len(order_scores) <= 11000, \
            f'Unexpected score row count: {len(order_scores)}'

    def test_high_risk_orders_have_lower_profit(self, order_scores):
        # Orders with loss_flag=1 should have lower avg profit_score
        flag1_avg = order_scores.loc[
            order_scores['loss_flag_35']==1, 'profit_score'].mean()
        flag0_avg = order_scores.loc[
            order_scores['loss_flag_35']==0, 'profit_score'].mean()
        assert flag1_avg < flag0_avg, \
            'Sanity check FAILED: flagged orders should have lower profit scores'


class TestCustomerFeatures:

    def test_no_duplicate_customers(self, customer_feat):
        dups = customer_feat['customer_id'].duplicated().sum()
        assert dups == 0, f'{dups} duplicate customer_ids in feature table'

    def test_cltv_positive(self, customer_feat):
        bad = (customer_feat['cltv_pred'] <= 0).sum()
        assert bad == 0, f'{bad} customers with CLTV <= 0'

    def test_frequency_at_least_1(self, customer_feat):
        bad = (customer_feat['frequency'] < 1).sum()
        assert bad == 0, f'{bad} customers with frequency < 1'

    def test_recency_days_non_negative(self, customer_feat):
        bad = (customer_feat['recency_days'] < 0).sum()
        assert bad == 0, f'{bad} customers with negative recency_days'

    def test_monetary_positive(self, customer_feat):
        bad = (customer_feat['monetary'] <= 0).sum()
        assert bad == 0, f'{bad} customers with monetary <= 0'