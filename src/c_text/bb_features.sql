WITH district_scores AS (
    SELECT issue, district_num,
           housing AS bb_housing, labor AS bb_labor, credit AS bb_credit,
           housing - LAG(housing) OVER w AS bb_housing_chg,
           labor   - LAG(labor)   OVER w AS bb_labor_chg,
           credit  - LAG(credit)  OVER w AS bb_credit_chg
    FROM scores
    WINDOW w AS (PARTITION BY district_num ORDER BY release_date)
),
issues AS (
    SELECT DISTINCT issue, release_date FROM scores
),
months AS (
    SELECT explode(sequence(DATE '{start}', DATE '{end}', INTERVAL 1 MONTH)) AS period
),
month_issue AS (
    SELECT m.period, max_by(i.issue, i.release_date) AS issue
    FROM months m JOIN issues i ON i.release_date < m.period
    GROUP BY m.period
)
SELECT s.state, mi.period,
       d.bb_housing, d.bb_labor, d.bb_credit, d.bb_housing_chg, d.bb_labor_chg, d.bb_credit_chg
FROM month_issue mi
JOIN district_scores d ON d.issue = mi.issue
JOIN state_map s ON s.district_num = d.district_num
ORDER BY s.state, mi.period
