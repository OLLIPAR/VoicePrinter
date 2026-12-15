import torch
import time

print("Отправляем тензоры на видеокарту...")
try:
    a = torch.randn(2000, 2000).cuda()
    b = torch.randn(2000, 2000).cuda()
    print("Тензоры на GPU. Начинаем вычисления...")
    
    start = time.time()
    # Матричное умножение
    c = torch.matmul(a, b)
    torch.cuda.synchronize()
    end = time.time()
    
    print(f"✅ УСПЕХ! Видеокарта работает. Время вычисления: {end - start:.4f} сек.")
    print(f"Использовано памяти: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")
except Exception as e:
    print(f"❌ ОШИБКА GPU: {e}")
