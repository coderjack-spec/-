
import sys
sys.path.insert(0, '.')
print('Testing main.py import...')
try:
    import main
    print('SUCCESS: main.py imported!')
    print(f'concrete_model: {main.concrete_model}')
    print(f'concrete_scaler: {main.concrete_scaler}')
    print(f'model_sand: {main.model_sand}')
    print(f'model_cement: {main.model_cement}')
    print(f'recommend_model: {main.recommend_model}')
except Exception as e:
    print(f'ERROR: {type(e).__name__}: {e}')
    import traceback
    print(traceback.format_exc())
