import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from statsmodels.stats.proportion import proportions_ztest, proportion_effectsize
from statsmodels.stats.power import NormalIndPower
from scipy.stats import chi2_contingency, beta

# Настройка страницы Streamlit
st.set_page_config(layout="wide")

st.title("A/B Test Tracking")
st.markdown("Загрузите CSV-файл для анализа A/B-теста.")

# Загрузка файла
uploaded_file = st.file_uploader("Upload your A/B test data (CSV format)", type="csv")

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.success("Файл успешно загружен!")
    
    st.markdown("---")
    st.subheader("Data:")
    st.dataframe(df.head())
    
    st.markdown("---")
    
    # Виджеты для выбора колонок
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        date_column = st.selectbox(
            "Select the date column", 
            options=df.columns
        )
    with col2:
        group_column = st.selectbox(
            "Select the group column", 
            options=df.columns
        )
    with col3:
        target_column = st.selectbox(
            "Select the target column", 
            options=df.columns
        )
    with col4:
        user_id_column = st.selectbox(
            "Select the user ID column", 
            options=df.columns,
            index=df.columns.get_loc('user_id') if 'user_id' in df.columns else 0
        )
        
    st.markdown("---")

    # Виджет для выбора типа теста
    test_type = st.selectbox(
        "Select a test type",
        options=["proportional_z"]
    )
    
    try:
        # Предобработка данных
        df_processed = df.copy()
        df_processed[date_column] = pd.to_datetime(df_processed[date_column]).dt.date
        
        # Расчет кумулятивных метрик
        df_processed = df_processed.sort_values(by=date_column)
        
        # Расчет ежедневных агрегированных данных
        daily_data = df_processed.groupby([date_column, group_column])[target_column].agg(['sum', 'count']).reset_index()
        daily_data.columns = ['date', 'group', 'conversions', 'sessions']

        # Расчет кумулятивных данных
        daily_data['cumulative_conversions'] = daily_data.groupby('group')['conversions'].cumsum()
        daily_data['cumulative_sessions'] = daily_data.groupby('group')['sessions'].cumsum()
        daily_data['cumulative_rate'] = daily_data['cumulative_conversions'] / daily_data['cumulative_sessions']

        # Расчет p-значения по дням
        daily_stats = []
        unique_dates = sorted(daily_data['date'].unique())

        for date in unique_dates:
            df_subset = daily_data[daily_data['date'] <= date]
            
            group_names = df_subset['group'].unique()
            if len(group_names) < 2:
                continue

            # Получение кумулятивных значений для теста
            conversions_a = df_subset[df_subset['group'] == group_names[0]]['conversions'].sum()
            sessions_a = df_subset[df_subset['group'] == group_names[0]]['sessions'].sum()
            conversions_b = df_subset[df_subset['group'] == group_names[1]]['conversions'].sum()
            sessions_b = df_subset[df_subset['group'] == group_names[1]]['sessions'].sum()

            if sessions_a > 0 and sessions_b > 0:
                count = np.array([conversions_a, conversions_b])
                nobs = np.array([sessions_a, sessions_b])
                _, p_value = proportions_ztest(count, nobs)
                daily_stats.append({
                    'Date': date,
                    'p_value': p_value,
                    'Cumulative Sample Size': sessions_a + sessions_b
                })
        
        daily_stats_df = pd.DataFrame(daily_stats)
        
        # Расчет финальных метрик
        final_conversions = daily_data.groupby('group')['conversions'].sum()
        final_sessions = daily_data.groupby('group')['sessions'].sum()
        
        final_rate_a = final_conversions.iloc[0] / final_sessions.iloc[0]
        final_rate_b = final_conversions.iloc[1] / final_sessions.iloc[1]
        
        # Расчет effect size
        effect_size = proportion_effectsize(final_rate_a, final_rate_b)

        # Вывод результатов
        st.subheader("Statistical Tests & Bayesian Analysis")
        
        with st.expander("Perform Statistical Tests & Bayesian Analysis"):
            st.markdown("### Z-Test для пропорций")
            z_stat, p_value = proportions_ztest(np.array(final_conversions), np.array(final_sessions))
            st.write(f"Z-статистика: **{z_stat:.4f}**")
            st.write(f"p-значение: **{p_value:.4f}**")
            st.write(f"Размер эффекта: **{effect_size:.4f}**")
            
            st.markdown("### Байесовский анализ")
            # Простой Байесовский анализ с использованием бета-распределения
            # Принимаем априорное распределение Beta(1,1), что является равномерным распределением
            alpha_a = 1 + final_conversions.iloc[0]
            beta_a = 1 + (final_sessions.iloc[0] - final_conversions.iloc[0])
            alpha_b = 1 + final_conversions.iloc[1]
            beta_b = 1 + (final_sessions.iloc[1] - final_conversions.iloc[1])

            # Создаем случайные выборки из апостериорных распределений
            samples = 100000
            posterior_a = beta.rvs(alpha_a, beta_a, size=samples)
            posterior_b = beta.rvs(alpha_b, beta_b, size=samples)

            # Вычисляем вероятность, что B > A
            prob_b_better = np.mean(posterior_b > posterior_a)
            st.write(f"Вероятность того, что группа B имеет более высокую конверсию: **{prob_b_better:.4f}**")


        with st.expander("Required Sample Size & Estimated Number of Days Needed"):
            st.markdown("### Расчет необходимого размера выборки")
            
            # Установка параметров для расчета
            alpha = st.slider("Уровень значимости (alpha)", min_value=0.01, max_value=0.1, value=0.05, step=0.01)
            power = st.slider("Мощность теста (power)", min_value=0.5, max_value=0.99, value=0.8, step=0.01)
            
            # Расчет размера выборки с помощью statsmodels
            try:
                n_total = NormalIndPower().solve_power(
                    effect_size=effect_size,
                    alpha=alpha,
                    power=power,
                    ratio=1.0,
                    alternative='two-sided'
                )
                n_per_group = int(np.ceil(n_total))
                st.write(f"Необходимый размер выборки на группу: **{n_per_group}**")
                
                # Оценка количества дней
                avg_sessions_per_day = daily_data['sessions'].sum() / len(unique_dates)
                if avg_sessions_per_day > 0:
                    days_needed = int(np.ceil(n_per_group * 2 / avg_sessions_per_day))
                    st.write(f"Оценка дней, необходимых для завершения теста: **{days_needed}**")
                else:
                    st.write("Невозможно оценить количество дней (нет данных о сессиях).")
            except Exception:
                st.warning("Невозможно рассчитать размер выборки. Убедитесь, что данные достаточно полные.")

        with st.expander("Plot Cumulative Metrics & Metric Distributions"):
            st.markdown("### Кумулятивные метрики")
            fig_cum_conv = px.line(
                daily_data, 
                x='date', 
                y='cumulative_rate', 
                color='group', 
                title='Кумулятивная конверсия по группам'
            )
            st.plotly_chart(fig_cum_conv, use_container_width=True)
            
            st.markdown("### Распределение конверсий на уровне пользователя")
            user_conversions = df.groupby(user_id_column)[target_column].sum().reset_index()
            fig_hist = px.histogram(
                user_conversions,
                x=target_column,
                title='Распределение конверсий на одного пользователя'
            )
            st.plotly_chart(fig_hist, use_container_width=True)

        with st.expander("Check A/B Group Bias"):
            st.markdown("### Распределение User ID по группам")
            
            # Вычисляем распределение user_id по группам
            # Используем binning для создания столбчатой диаграммы
            df_users = df.groupby([group_column, user_id_column]).size().reset_index(name='count')
            
            fig_bias = px.histogram(
                df_users,
                x=user_id_column,
                color=group_column,
                barmode='overlay',
                histnorm='percent', # Отображаем процентное соотношение, как на скриншоте
                title="Distribution of User ID by Control and Treatment Group"
            )
            fig_bias.update_layout(yaxis_title="Percentage")
            st.plotly_chart(fig_bias, use_container_width=True)


        with st.expander("Analyze Seasonality"):
            st.markdown("### Ежедневная сезонность")
            df_seasonality = df_processed.copy()
            df_seasonality['day_of_week'] = df_seasonality[date_column].apply(lambda x: x.strftime('%A'))
            
            # Агрегация по дню недели
            daily_conversions = df_seasonality.groupby('day_of_week')[target_column].sum()
            daily_sessions = df_seasonality.groupby('day_of_week')[target_column].count()
            daily_rate = daily_conversions / daily_sessions
            
            fig_season = px.bar(
                daily_rate,
                y=daily_rate.values,
                x=daily_rate.index,
                title="Конверсия по дням недели"
            )
            st.plotly_chart(fig_season, use_container_width=True)

        with st.expander("Plot Cumulative Target"):
            st.markdown("### Кумулятивная конверсия по группам")
            fig_cum_conv_only = px.line(
                daily_data, 
                x='date', 
                y='cumulative_conversions', 
                color='group', 
                title='Кумулятивная конверсия по группам'
            )
            st.plotly_chart(fig_cum_conv_only, use_container_width=True)

    except Exception as e:
        st.error(f"Произошла ошибка при обработке данных: {e}")
        st.info("Убедитесь, что вы выбрали правильные колонки для анализа.")
