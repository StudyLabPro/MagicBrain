import { type Translation } from './model'

export function content(t:Translation) {
  return {
    pulse: {
      title:t('Импульс','Impulse'),
      body:t('Передайте сигнал через шесть групп нейронов. Поднимите порог, чтобы увидеть, где сигнал затихнет.','Pass a signal through six neuron groups. Raise the threshold to see when the signal dies out.'),
      controls:[t('Сила стимула','Stimulus strength'),t('Порог активации','Firing threshold')],
      method:t('Каждая группа состоит из 16 ячеек с утечкой заряда. При достижении порога ячейка выдаёт импульс, сбрасывает заряд и отдыхает один такт. В следующую группу поступает доля сработавших ячеек.','Each group has 16 leaky cells. A cell that reaches threshold fires, resets and rests for one step. The fraction that fired feeds the next group.'),
    },
    attention: {
      title:t('Внимание','Attention'),
      body:t('Отделите полезный сигнал от помех. Сильное сглаживание способно скрыть быстрые изменения.','Separate the desired signal from interference. Too much smoothing can hide fast changes.'),
      controls:[t('Сглаживание','Smoothing'),t('Помехи','Interference')],
      method:t('Смешиваем вход и среднее за три такта. Ошибка до и после фильтрации — средняя абсолютная разность с известным чистым сигналом. Это упрощённая модель отбора сигнала.','The filter blends the input with a three-step trailing average. Both errors are mean absolute differences from the known clean signal. This is a simplified signal selection model.'),
    },
    memory: {
      title:t('Память','Memory'),
      body:t('Укажите знакомые точки. Касание меняет ячейку между «есть», «нет» и «не знаю».','Mark the dots you recognise. Tap to cycle between on, off and unknown.'),
      controls:[],
      method:t('В памяти три образца — плюс, крест и кольцо. Исключаем несовместимые с вашими ответами. Восстанавливаем точку только при согласии всех оставшихся образцов. При конфликте сохраняются только ваши ответы.','Memory stores a plus sign, a cross and a ring. Only patterns matching all your answers remain. Consensus fills a cell only if all candidates agree. If none agree, only your answers remain.'),
    },
    forecast:{
      title:t('Прогноз','Forecast'),
      body:t('Модель видит первые 60 тактов волны. Измените частоту после границы и сравните продолжение с прогнозом.','The model sees the first 60 steps. Change the frequency after the cutoff and compare the actual wave with the forecast.'),
      controls:[t('Частота','Frequency'),t('Сдвиг частоты','Frequency shift')],
      method:t('Подбираем коэффициент c методом наименьших квадратов на первой половине сигнала. Рекуррентное правило xₜ = c xₜ₋₁ − xₜ₋₂ прогнозирует вторую половину без доступа к истинным значениям. Ошибка измерена только на отложенных данных.','Fit c by least squares on the first half. The recurrence xₜ = c xₜ₋₁ − xₜ₋₂ predicts the rest without access to the true values. Error is measured only on the held-out half.'),
    },
    motion:{
      title:t('Движение','Movement'),
      body:t('Настройте привод виртуального манипулятора. Сравните скорость отклика и колебания вокруг цели.','Tune a virtual actuator. Compare how quickly it moves and how far it overshoots the target.'),
      controls:[t('Чувствительность','Sensitivity'),t('Торможение','Damping')],
      method:t('Ускорение зависит от отклонения от цели. Торможение рассеивает часть скорости на каждом такте. Считаем наибольшую и среднюю абсолютную ошибки положения. Эта модель не отправляет команды устройствам.','Acceleration follows the position error. Damping removes some velocity each step. The panel shows peak and mean absolute position errors. This simulation sends no device commands.'),
    },
    learning:{
      title:t('Адаптация','Adaptation'),
      body:t('На 61-м такте изменяется требуемый отклик. Подберите скорость обучения и посмотрите, как меняется вес связи.','At step 61 the desired response changes. Tune the learning rate to see how a connection weight adjusts.'),
      controls:[t('Скорость обучения','Learning rate'),t('Перемена цели','Target change')],
      method:t('Один вес обновляется по правилу наименьшей средней квадратичной ошибки. К текущему весу прибавляется произведение скорости обучения, ошибки и входа. В каждом опыте обучение начинается с нуля.','A single weight follows the least mean squares rule. Add the product of learning rate, error and input to the weight. Each trial starts at zero.'),
    },
  }
}
