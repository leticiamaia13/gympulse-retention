-- Build the Analytical Base Table (ABT) from modular Feature Store CTEs
DROP TABLE IF EXISTS abt_gym_churn;

CREATE TABLE abt_gym_churn AS
WITH fs_engagement AS (
    -- Behavioral frequency, decay, and recency proxies
    SELECT
        member_id,
        avg_class_frequency_total,
        avg_class_frequency_current_month,
        ROUND(avg_class_frequency_current_month - avg_class_frequency_total, 3) AS visit_drop_diff,
        ROUND(
            COALESCE(
                avg_class_frequency_current_month / NULLIF(avg_class_frequency_total, 0),
                0.0
            ),
            3
        ) AS freq_decay_ratio,
        ROUND(avg_class_frequency_current_month * 4.0, 2) AS est_visits_28d,
        CASE
            WHEN avg_class_frequency_current_month * 4.0 < 1.0 THEN 1
            ELSE 0
        END AS is_ghost_member,
        CASE
            WHEN avg_class_frequency_current_month <= 0.25 THEN 28.0
            ELSE ROUND(7.0 / avg_class_frequency_current_month, 2)
        END AS est_days_between_visits
    FROM raw_gym_members
),
fs_contract_value AS (
    -- Commitment, renewal pressure, and monetary value
    SELECT
        member_id,
        lifetime,
        contract_period,
        month_to_end_contract,
        avg_additional_charges_total,
        CASE WHEN contract_period = 1 THEN 1 ELSE 0 END AS is_short_contract,
        ROUND(
            1.0 - (month_to_end_contract * 1.0 / NULLIF(contract_period, 0)),
            3
        ) AS contract_progress_pct,
        ROUND(avg_additional_charges_total / (lifetime + 1.0), 2) AS spend_per_month
    FROM raw_gym_members
),
fs_social_profile AS (
    -- Community hooks and demographics
    SELECT
        member_id,
        gender,
        age,
        near_location,
        partner,
        promo_friends,
        phone,
        group_visits,
        (group_visits + promo_friends + partner) AS social_anchor_score,
        CASE
            WHEN group_visits = 0 AND promo_friends = 0 THEN 1
            ELSE 0
        END AS is_isolated_solo
    FROM raw_gym_members
)
SELECT
    r.member_id,

    -- Profile & Social features
    sp.gender,
    sp.age,
    sp.near_location,
    sp.partner,
    sp.promo_friends,
    sp.phone,
    sp.group_visits,
    sp.social_anchor_score,
    sp.is_isolated_solo,

    -- Contract & Value features
    cv.lifetime,
    cv.contract_period,
    cv.month_to_end_contract,
    cv.is_short_contract,
    cv.contract_progress_pct,
    cv.avg_additional_charges_total,
    cv.spend_per_month,

    -- Engagement & Recency Proxy features
    eng.avg_class_frequency_total,
    eng.avg_class_frequency_current_month,
    eng.visit_drop_diff,
    eng.freq_decay_ratio,
    eng.est_visits_28d,
    eng.is_ghost_member,
    eng.est_days_between_visits,

    -- Lifecycle & Behavioral Persona (from Phase 2)
    seg.lifecycle_stage,
    seg.cluster_id,
    seg.persona_name,

    -- Target variable
    r.churn
FROM raw_gym_members r
JOIN fs_engagement eng      ON r.member_id = eng.member_id
JOIN fs_contract_value cv   ON r.member_id = cv.member_id
JOIN fs_social_profile sp   ON r.member_id = sp.member_id
JOIN member_segments seg    ON r.member_id = seg.member_id;
