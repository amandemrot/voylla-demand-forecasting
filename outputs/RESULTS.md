```
Test period: last 12 weeks from 2025-10-06 (simulated data)
Random Forest forecast error (WAPE): 18.1%
Naive 'same as last week' error (WAPE): 44.5%
Naive 'same week last year' error (WAPE): 53.8%
Error reduction vs last-week baseline: 59%
Top features: {'avg_discount': 0.328, 'roll_4': 0.305, 'lag_1': 0.102, 'category_Earrings': 0.072, 'category_Watches': 0.038, 'lag_2': 0.033}

Price elasticity by category:
           category  estimated_elasticity  true_elasticity_in_simulation    r2  avg_discount_pct
Bangles & Bracelets                 -1.86                           -1.7 0.846              15.1
           Earrings                 -1.94                           -1.9 0.899              14.4
      Necklace Sets                 -1.73                           -1.6 0.850              14.1
           Pendants                 -1.67                           -1.8 0.854              15.6
              Rings                 -2.15                           -2.0 0.908              15.1
            Watches                 -1.19                           -1.3 0.690              14.4

Recommended discounts (assumed unit cost = 30% of MRP):
           category  current_avg_discount_pct  recommended_discount_pct  profit_index_at_recommended
Bangles & Bracelets                      15.1                        35                        1.114
           Earrings                      14.4                        38                        1.156
      Necklace Sets                      14.1                        29                        1.059
           Pendants                      15.6                        25                        1.039
              Rings                      15.1                        44                        1.292
            Watches                      14.4                         0                        1.000
```
