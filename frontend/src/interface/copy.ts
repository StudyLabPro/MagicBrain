import { type Translation } from './model'

export function content(t:Translation) {
  return {
    pulse: {
      title:t('Импульс','Impulse'),
      body:t('Дойдёт ли сигнал до шестой группы нейронов? Подними порог и следи за оранжевой линией.',
        'Will the signal reach the sixth group of neurons? Raise the threshold and watch the orange line.'),
      controls:[t('Сила стимула','Stimulus strength'),t('Порог активации','Firing threshold')],
      method:t('В каждой из шести групп по 16 ячеек. Ячейка накапливает заряд и на каждом такте теряет его часть. Достигнув порога, она выдаёт импульс, сбрасывает заряд и пропускает один такт. Сила сигнала для следующей группы зависит от доли сработавших ячеек. Прочерк в поле «Первый выход» означает, что последняя группа так и не ответила.',
        'Each of the six groups has 16 cells. A cell stores charge and loses a little each step. At the threshold it fires, resets and rests for one step. The fraction of cells that fired determines the signal strength for the next group. A dash under First output means the last group never fired.'),
    },
    attention: {
      title:t('Внимание','Attention'),
      body:t('Убери помехи и добавь сглаживание. Почему фильтр теперь увеличивает ошибку?',
        'Set interference to zero, then increase smoothing. Why does the filter now make the error larger?'),
      controls:[t('Сглаживание','Smoothing'),t('Помехи','Interference')],
      method:t('Фильтр смешивает текущее значение со средним за последние три такта. Так он ослабляет помехи, но может сгладить и резкие изменения самого сигнала. В этом опыте мы знаем чистый сигнал и можем сравнить с ним обе линии. Для каждой считаем среднюю абсолютную ошибку.',
        'The filter blends the current reading with the average of the last three. This can reduce interference and also smooth out sudden changes in the signal itself. Here we know the clean signal, so we can measure the mean absolute error of each trace against it.'),
    },
    memory: {
      title:t('Память','Memory'),
      body:t('Крест или плюс? Меняй верхнюю левую клетку. Точка означает «не знаю».',
        'A diagonal cross or a plus sign? Tap the top left cell. A small dot means unknown.'),
      controls:[],
      method:t('Голубая клетка означает «есть», тёмная — «нет», точка — «не знаю». В памяти три рисунка — плюс, крест и кольцо. Подсказки исключают рисунки, которые им противоречат. Модель заполняет пропуск, если все оставшиеся рисунки совпадают в этой клетке. Когда ни один не подходит, видны только твои отметки.',
        'A blue cell means on, a dark cell means off and a dot means unknown. Memory holds a plus sign, a diagonal cross and a ring. Your clues rule out patterns that disagree with them. The model fills a gap only if all remaining patterns agree on that cell. If none match, only your own marks remain.'),
    },
    forecast:{
      title:t('Прогноз','Forecast'),
      body:t('Сначала убери сдвиг частоты, затем увеличь его. Где сигнал расходится с прогнозом?',
        'Set the frequency shift to zero, then raise it. Where does the signal diverge from the forecast?'),
      controls:[t('Частота','Frequency'),t('Сдвиг частоты','Frequency shift')],
      method:t('По первым 60 значениям волны модель подбирает коэффициент c методом наименьших квадратов. Затем она берёт два последних значения и продолжает волну по формуле xₜ = c xₜ₋₁ − xₜ₋₂. После пунктирной линии частота сигнала может измениться, а коэффициент остаётся прежним. Среднюю абсолютную ошибку считаем только за последние 60 тактов.',
        'The model fits a coefficient c by least squares using the first 60 samples. It predicts each new value from the previous two using xₜ = c xₜ₋₁ − xₜ₋₂. After the dashed line the frequency may change, but c stays fixed. We measure mean absolute error over the last 60 steps only.'),
    },
    motion:{
      title:t('Движение','Movement'),
      body:t('Как быстро манипулятор достигает цели? Усиль торможение и сравни колебания.',
        'How quickly does the arm reach its target? Increase damping and compare the oscillations.'),
      controls:[t('Чувствительность','Sensitivity'),t('Торможение','Damping')],
      method:t('Чем дальше виртуальный манипулятор от цели, тем сильнее он ускоряется в её сторону. Торможение снижает скорость на каждом такте. На панели видны наибольшее и среднее абсолютное отклонения от цели. Модель работает в браузере и не управляет реальными устройствами.',
        'The further the virtual arm is from the target, the more strongly it accelerates towards it. Damping reduces its speed at each step. The panel shows the maximum and mean absolute position errors. The model runs in your browser and sends no commands to real devices.'),
    },
    learning:{
      title:t('Адаптация','Adaptation'),
      body:t('На 61-м такте меняется цель. Увеличь скорость обучения. Как быстро отклик догонит образец?',
        'The target changes at step 61. Raise the learning rate. How quickly does the response catch up?'),
      controls:[t('Скорость обучения','Learning rate'),t('Изменение цели','Target change')],
      method:t('В начале опыта вес единственной связи равен нулю. На каждом такте модель умножает входной сигнал на вес и сравнивает отклик с образцом. По правилу LMS она прибавляет к весу произведение трёх величин — скорости обучения, разности между образцом и откликом и входного сигнала. На панели видны итоговый вес и средняя абсолютная ошибка за весь опыт.',
        'The single connection starts with a weight of zero. At each step the model multiplies the input by the weight and compares the response with the target. The least mean squares (LMS) rule adds the learning rate times the error times the input to the weight. The error is the target minus the response. The panel shows the final weight and mean absolute error over the full run.'),
    },
  }
}
