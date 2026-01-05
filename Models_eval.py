import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import warnings
from Model_classes import RNN_WeatherPredictor, LSTMWeatherPredictor, GRUTemperaturePredictor
warnings.filterwarnings('ignore')

class MultiModelPredictionDataset:
    def __init__(self, data_path='datasets/weather_filtered.parquet'):
        self.data_path = data_path
        self.features = ['temp', 'humidity', 'precip', 'windspeed', 'cloudcover']
        self.target_feature = 'temp'
        self.sequence_length = 7
        
        print("Loading models...")
        self.rnn_predictor = RNN_WeatherPredictor('pretrained/vanilla_rnn_weather.pth')
        self.lstm_predictor = LSTMWeatherPredictor('pretrained/lstm_weather.pth')
        self.gru_predictor = GRUTemperaturePredictor('pretrained/gru_weather.pth')
        
        self.df = self._load_and_prepare_data()
        
        self.rnn_predictor.set_scaler(self.gru_predictor.scaler)
        self.lstm_predictor.set_scaler(self.gru_predictor.scaler)
        
        print("All models loaded successfully!")
    
    def _load_and_prepare_data(self):
        """Load and prepare the weather data"""
        df = pd.read_parquet(self.data_path)
        df['datetime'] = pd.to_datetime(df['datetime'])
        df = df.sort_values('datetime').reset_index(drop=True)
        
        if 'name' in df.columns:
            df = df[df['name'] == 'ankara'].copy()
        df[self.features] = df[self.features].fillna(method='ffill')
        
        return df
    
    def create_prediction_dataset(self, start_date=None, end_date=None, test_size=0.2):
        print("Creating prediction dataset...")
        
        if start_date:
            start_date = pd.to_datetime(start_date)
        else:
            start_date = self.df['datetime'].iloc[0] + timedelta(days=self.sequence_length)
        
        if end_date:
            end_date = pd.to_datetime(end_date)
        else:
            end_date = self.df['datetime'].iloc[-1]
        
        mask = (self.df['datetime'] >= start_date) & (self.df['datetime'] <= end_date)
        df_filtered = self.df[mask].copy()
        
        split_idx = int(len(df_filtered) * (1 - test_size))
        df_test = df_filtered.iloc[split_idx:].reset_index(drop=True)
        
        predictions_data = []
        
        print(f"Generating predictions for {len(df_test) - self.sequence_length} days...")
        for i in tqdm(range(self.sequence_length, len(df_test))):
            sequence_data = df_test.iloc[i-self.sequence_length:i]
            
            scaled_sequence = self.gru_predictor.scaler.transform(sequence_data[self.features])
            
            actual_date = df_test.iloc[i]['datetime']
            actual_value = df_test.iloc[i][self.target_feature]
            
            try:
                rnn_pred = self.rnn_predictor.predict_next_day(scaled_sequence)
                lstm_pred = self.lstm_predictor.predict_next_day(scaled_sequence)
                gru_pred = self.gru_predictor.predict_next_day(
                    self.gru_predictor.prepare_input_sequence(sequence_data[self.features].values)
                )
                
                predictions_data.append({
                    'date': actual_date,
                    'actual_value': actual_value,
                    'RNN_pred': rnn_pred,
                    'LSTM_pred': lstm_pred,
                    'GRU_pred': gru_pred
                })
                
            except Exception as e:
                print(f"Error predicting for date {actual_date}: {e}")
                continue
        
        results_df = pd.DataFrame(predictions_data)
        
        results_df['RNN_error'] = results_df['RNN_pred'] - results_df['actual_value']
        results_df['LSTM_error'] = results_df['LSTM_pred'] - results_df['actual_value']
        results_df['GRU_error'] = results_df['GRU_pred'] - results_df['actual_value']
        
        results_df['RNN_abs_error'] = abs(results_df['RNN_error'])
        results_df['LSTM_abs_error'] = abs(results_df['LSTM_error'])
        results_df['GRU_abs_error'] = abs(results_df['GRU_error'])
        
        return results_df
    
    def create_rolling_predictions(self, window_size=30):
        full_predictions = self.create_prediction_dataset()
        
        for model in ['RNN', 'LSTM', 'GRU']:
            full_predictions[f'{model}_rolling_avg'] = full_predictions[f'{model}_pred'].rolling(
                window=window_size, center=True
            ).mean()
            full_predictions[f'{model}_rolling_std'] = full_predictions[f'{model}_pred'].rolling(
                window=window_size, center=True
            ).std()
        
        return full_predictions
    
    def evaluate_models(self, predictions_df):
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
        
        evaluation = {}
        
        for model_name in ['RNN', 'LSTM', 'GRU']:
            pred_col = f'{model_name}_pred'
            actual = predictions_df['actual_value']
            pred = predictions_df[pred_col]
            
            mae = mean_absolute_error(actual, pred)
            rmse = np.sqrt(mean_squared_error(actual, pred))
            r2 = r2_score(actual, pred)
            
            mape = np.mean(np.abs((actual - pred) / actual)) * 100
            
            evaluation[model_name] = {
                'MAE': mae,
                'RMSE': rmse,
                'R2': r2,
                'MAPE': mape,
                'Avg_Prediction': pred.mean(),
                'Std_Prediction': pred.std()
            }
        
        return evaluation
    
    def save_dataset(self, predictions_df, output_path='predictions_comparison.csv'):
        predictions_df.to_csv(output_path, index=False)
        print(f"Dataset saved to {output_path}")
        
        summary = self.evaluate_models(predictions_df)
        summary_df = pd.DataFrame(summary).T
        summary_df.to_csv('model_comparison_summary.csv')
        print(f"Summary statistics saved to model_comparison_summary.csv")
        
        return output_path
    
    def visualize_predictions(self, predictions_df, start_date=None, end_date=None):
        if start_date or end_date:
            mask = pd.Series([True] * len(predictions_df))
            if start_date:
                mask = mask & (predictions_df['date'] >= pd.to_datetime(start_date))
            if end_date:
                mask = mask & (predictions_df['date'] <= pd.to_datetime(end_date))
            plot_data = predictions_df[mask].copy()
        else:
            plot_data = predictions_df.copy()
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        axes[0, 0].plot(plot_data['date'], plot_data['actual_value'], 
                       label='Actual', color='black', linewidth=2, alpha=0.7)
        axes[0, 0].plot(plot_data['date'], plot_data['RNN_pred'], 
                       label='RNN', color='blue', alpha=0.6)
        axes[0, 0].plot(plot_data['date'], plot_data['LSTM_pred'], 
                       label='LSTM', color='green', alpha=0.6)
        axes[0, 0].plot(plot_data['date'], plot_data['GRU_pred'], 
                       label='GRU', color='red', alpha=0.6)
        axes[0, 0].set_title('Temperature Predictions: RNN vs LSTM vs GRU')
        axes[0, 0].set_xlabel('Date')
        axes[0, 0].set_ylabel('Temperature (°C)')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        errors = pd.DataFrame({
            'RNN': plot_data['RNN_error'],
            'LSTM': plot_data['LSTM_error'],
            'GRU': plot_data['GRU_error']
        })
        axes[0, 1].boxplot([errors['RNN'], errors['LSTM'], errors['GRU']], 
                          labels=['RNN', 'LSTM', 'GRU'])
        axes[0, 1].set_title('Prediction Error Distribution')
        axes[0, 1].set_ylabel('Error (°C)')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].axhline(y=0, color='r', linestyle='--', alpha=0.5)
        
        axes[1, 0].plot(plot_data['date'], plot_data['RNN_abs_error'], 
                       label='RNN', color='blue', alpha=0.6)
        axes[1, 0].plot(plot_data['date'], plot_data['LSTM_abs_error'], 
                       label='LSTM', color='green', alpha=0.6)
        axes[1, 0].plot(plot_data['date'], plot_data['GRU_abs_error'], 
                       label='GRU', color='red', alpha=0.6)
        axes[1, 0].set_title('Absolute Prediction Errors Over Time')
        axes[1, 0].set_xlabel('Date')
        axes[1, 0].set_ylabel('Absolute Error (°C)')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        models = ['RNN', 'LSTM', 'GRU']
        colors = ['blue', 'green', 'red']
        
        for model, color in zip(models, colors):
            axes[1, 1].scatter(plot_data['actual_value'], plot_data[f'{model}_pred'], 
                             alpha=0.5, label=model, color=color, s=20)
        
        min_val = min(plot_data['actual_value'].min(), 
                     plot_data['RNN_pred'].min(), 
                     plot_data['LSTM_pred'].min(), 
                     plot_data['GRU_pred'].min())
        max_val = max(plot_data['actual_value'].max(), 
                     plot_data['RNN_pred'].max(), 
                     plot_data['LSTM_pred'].max(), 
                     plot_data['GRU_pred'].max())
        
        axes[1, 1].plot([min_val, max_val], [min_val, max_val], 
                       'k--', alpha=0.5, label='Perfect Prediction')
        axes[1, 1].set_title('Actual vs Predicted Values')
        axes[1, 1].set_xlabel('Actual Temperature (°C)')
        axes[1, 1].set_ylabel('Predicted Temperature (°C)')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('model_comparison_plots.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return fig
    
    def create_detailed_report(self, predictions_df):
        evaluation = self.evaluate_models(predictions_df)
        
        report = {
            'dataset_info': {
                'total_predictions': len(predictions_df),
                'date_range': {
                    'start': predictions_df['date'].min(),
                    'end': predictions_df['date'].max()
                },
                'actual_statistics': {
                    'mean': predictions_df['actual_value'].mean(),
                    'std': predictions_df['actual_value'].std(),
                    'min': predictions_df['actual_value'].min(),
                    'max': predictions_df['actual_value'].max()
                }
            },
            'model_performance': evaluation,
            'best_model_by_metric': {}
        }
        
        # Find best model for each metric
        metrics = ['MAE', 'RMSE', 'R2', 'MAPE']
        for metric in metrics:
            best_model = None
            best_value = float('inf') if metric != 'R2' else -float('inf')
            
            for model_name, metrics_dict in evaluation.items():
                value = metrics_dict[metric]
                
                if metric == 'R2':
                    if value > best_value:
                        best_value = value
                        best_model = model_name
                else:
                    if value < best_value:
                        best_value = value
                        best_model = model_name
            
            report['best_model_by_metric'][metric] = {
                'model': best_model,
                'value': best_value
            }
        
        return report


if __name__ == "__main__":
    
    predictor = MultiModelPredictionDataset()
    
    print("\n1. Creating predictions dataset...")
    predictions_df = predictor.create_prediction_dataset(
        start_date='2023-01-01',
        end_date=None,
        test_size=0.2
    )
    
    print(f"\nCreated dataset with {len(predictions_df)} predictions")
    print(f"Date range: {predictions_df['date'].min()} to {predictions_df['date'].max()}")
    
    print("\n2. Evaluating model performance...")
    evaluation = predictor.evaluate_models(predictions_df)
    
    for model_name, metrics in evaluation.items():
        print(f"\n{model_name}:")
        for metric_name, value in metrics.items():
            if metric_name in ['MAE', 'RMSE', 'Avg_Prediction', 'Std_Prediction']:
                print(f"  {metric_name}: {value:.2f}°C")
            elif metric_name == 'MAPE':
                print(f"  {metric_name}: {value:.2f}%")
            else:
                print(f"  {metric_name}: {value:.4f}")
    
    print("\n3. Saving dataset...")
    output_path = predictor.save_dataset(predictions_df, 'model_predictions_comparison.csv')
    
    print("\n4. Creating detailed report...")
    report = predictor.create_detailed_report(predictions_df)
    
    print("\n=== Dataset Summary ===")
    print(f"Total predictions: {report['dataset_info']['total_predictions']}")
    print(f"Date range: {report['dataset_info']['date_range']['start']} to "
          f"{report['dataset_info']['date_range']['end']}")
    
    print("\n=== Best Models ===")
    for metric, info in report['best_model_by_metric'].items():
        print(f"{metric}: {info['model']} (value: {info['value']:.4f})")
    
    print("\n5. Generating visualizations...")
    predictor.visualize_predictions(predictions_df)
    
    print("\n=== First 10 rows of the dataset ===")
    print(predictions_df[['date', 'actual_value', 'RNN_pred', 'LSTM_pred', 'GRU_pred']].head(10))
    
    print("\n=== Process completed successfully! ===")