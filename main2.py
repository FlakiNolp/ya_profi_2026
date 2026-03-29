import math
from dataclasses import dataclass
from enum import Enum
from typing import Iterable
from abc import ABC, abstractmethod


class PlanningError(Exception):
    """Базовая ошибка алгоритма планирования."""


class ValidationError(PlanningError):
    """Ошибка входных данных."""


class ReferenceDataNotFoundError(PlanningError):
    """В справочнике не хватает данных для расчета."""


class TransportType(str, Enum):
    WAGON = "wagon"
    TRUCK = "truck"

    @classmethod
    def from_user_value(cls, value: str) -> "TransportType":
        normalized = value.strip().lower()
        aliases = {
            "wagon": cls.WAGON,
            "вагон": cls.WAGON,
            "жд": cls.WAGON,
            "жд вагон": cls.WAGON,
            "truck": cls.TRUCK,
            "машина": cls.TRUCK,
            "авто": cls.TRUCK,
            "автотранспорт": cls.TRUCK,
            "еврофура": cls.TRUCK,
            "грузовик": cls.TRUCK,
        }
        if normalized not in aliases:
            raise ValidationError(
                "Вид транспорта должен быть одним из значений: wagon, truck, вагон, машина."
            )
        return aliases[normalized]

    @property
    def display_name(self) -> str:
        return "ЖД вагон" if self is TransportType.WAGON else "Еврофура"


@dataclass(frozen=True, slots=True)
class PipeSpec:
    """Характеристики трубы, которые вводит пользователь."""

    diameter_mm: int
    wall_thickness_mm: int
    length_m: float
    unit_weight_t: float | None = None

    @property
    def normalized_length_m(self) -> float:
        return round(self.length_m, 3)


@dataclass(frozen=True, slots=True)
class OrderLine:
    """Одна позиция заказа."""

    spec: PipeSpec
    quantity: int


@dataclass(frozen=True, slots=True)
class Transport:
    """Справочник транспорта."""

    transport_type: TransportType
    name: str
    useful_width_m: float
    useful_height_m: float
    useful_length_m: float
    payload_t: float | None = None


@dataclass(frozen=True, slots=True)
class LoadingRule:
    """Норма загрузки для конкретного сортамента и вида транспорта."""

    transport_type: TransportType
    diameter_mm: int
    wall_thickness_mm: int
    min_total_weight_t: float
    max_total_weight_t: float
    pipe_length_m: float
    min_pipes: int
    max_pipes: int

    @property
    def spec_key(self) -> tuple[int, int, float]:
        return self.diameter_mm, self.wall_thickness_mm, round(self.pipe_length_m, 3)

    @property
    def rule_key(self) -> tuple[TransportType, int, int, float]:
        return self.transport_type, self.diameter_mm, self.wall_thickness_mm, round(self.pipe_length_m, 3)

    @property
    def conservative_weight_per_pipe_t(self) -> float:
        """
        Если пользователь не задал вес одной трубы,
        берем безопасную оценку по справочным данным.
        """
        return self.max_total_weight_t / self.min_pipes


@dataclass(frozen=True, slots=True)
class ShipmentPlan:
    """Результат расчета для одного вида транспорта."""

    transport: Transport
    capacity_per_unit: int
    units_required: int
    total_pipes: int
    full_units: int
    last_unit_pipes: int


@dataclass(frozen=True, slots=True)
class PlanningResult:
    """Итог расчета по заказу."""

    order: OrderLine
    selected: ShipmentPlan
    alternatives: tuple[ShipmentPlan, ...]


class LoadingRuleRepository(ABC):
    """Абстракция хранилища справочных норм."""

    @abstractmethod
    def find_by_spec(self, spec: PipeSpec) -> tuple[LoadingRule, ...]:
        raise NotImplementedError

    @abstractmethod
    def upsert(self, rule: LoadingRule) -> None:
        raise NotImplementedError

    @abstractmethod
    def list_all(self) -> tuple[LoadingRule, ...]:
        raise NotImplementedError


class InMemoryLoadingRuleRepository(LoadingRuleRepository):
    """Хранилище справочных норм в памяти."""

    def __init__(self, rules: Iterable[LoadingRule]) -> None:
        self._index: dict[tuple[int, int, float], list[LoadingRule]] = {}
        for rule in rules:
            self.upsert(rule)

    def find_by_spec(self, spec: PipeSpec) -> tuple[LoadingRule, ...]:
        key = (spec.diameter_mm, spec.wall_thickness_mm, spec.normalized_length_m)
        return tuple(self._index.get(key, []))

    def upsert(self, rule: LoadingRule) -> None:
        key = rule.spec_key
        rules = self._index.setdefault(key, [])

        for index, existing_rule in enumerate(rules):
            if existing_rule.transport_type == rule.transport_type:
                rules[index] = rule
                break
        else:
            rules.append(rule)

    def list_all(self) -> tuple[LoadingRule, ...]:
        result: list[LoadingRule] = []
        for rules in self._index.values():
            result.extend(rules)
        return tuple(
            sorted(
                result,
                key=lambda item: (
                    item.transport_type.value,
                    item.diameter_mm,
                    item.wall_thickness_mm,
                    item.pipe_length_m,
                ),
            )
        )


class OrderValidator:
    """Проверка входных данных заказа и справочников."""

    @staticmethod
    def validate_order(order: OrderLine) -> None:
        if order.spec.diameter_mm <= 0:
            raise ValidationError("Диаметр трубы должен быть больше 0.")
        if order.spec.wall_thickness_mm <= 0:
            raise ValidationError("Толщина стенки трубы должна быть больше 0.")
        if order.spec.length_m <= 0:
            raise ValidationError("Длина трубы должна быть больше 0.")
        if order.spec.unit_weight_t is not None and order.spec.unit_weight_t <= 0:
            raise ValidationError("Вес одной трубы должен быть больше 0.")
        if order.quantity <= 0:
            raise ValidationError("Количество труб должно быть больше 0.")

    @staticmethod
    def validate_transport(transport: Transport) -> None:
        if transport.useful_width_m <= 0:
            raise ValidationError("Полезная ширина транспорта должна быть больше 0.")
        if transport.useful_height_m <= 0:
            raise ValidationError("Полезная высота транспорта должна быть больше 0.")
        if transport.useful_length_m <= 0:
            raise ValidationError("Полезная длина транспорта должна быть больше 0.")
        if transport.payload_t is not None and transport.payload_t <= 0:
            raise ValidationError("Грузоподъемность транспорта должна быть больше 0.")

    @staticmethod
    def validate_rule(rule: LoadingRule) -> None:
        if rule.diameter_mm <= 0:
            raise ValidationError("Диаметр в норме загрузки должен быть больше 0.")
        if rule.wall_thickness_mm <= 0:
            raise ValidationError("Толщина стенки в норме загрузки должна быть больше 0.")
        if rule.pipe_length_m <= 0:
            raise ValidationError("Длина трубы в норме загрузки должна быть больше 0.")
        if rule.min_total_weight_t <= 0 or rule.max_total_weight_t <= 0:
            raise ValidationError("Вес в норме загрузки должен быть больше 0.")
        if rule.min_total_weight_t > rule.max_total_weight_t:
            raise ValidationError("Минимальный вес не может быть больше максимального.")
        if rule.min_pipes <= 0 or rule.max_pipes <= 0:
            raise ValidationError("Количество труб в норме загрузки должно быть больше 0.")
        if rule.min_pipes > rule.max_pipes:
            raise ValidationError("Минимальное количество труб не может быть больше максимального.")


class TransportPlanner:
    """
    Сервис расчета оптимального транспорта.

    Правило выбора:
    1. минимальное число единиц транспорта;
    2. при равенстве — транспорт с пользовательским приоритетом.
    """

    def __init__(
        self,
        repository: LoadingRuleRepository,
        transport_catalog: dict[TransportType, Transport],
    ) -> None:
        self._repository = repository
        self._transport_catalog = transport_catalog

    def plan(self, order: OrderLine, preferred_transport: TransportType) -> PlanningResult:
        OrderValidator.validate_order(order)

        rules = self._repository.find_by_spec(order.spec)
        if not rules:
            raise ReferenceDataNotFoundError(
                "Для указанного сортамента трубы нет справочных норм."
            )

        candidates: list[ShipmentPlan] = []
        for rule in rules:
            candidate = self._build_candidate(order=order, rule=rule)
            if candidate is not None:
                candidates.append(candidate)

        if not candidates:
            raise PlanningError(
                "Не удалось подобрать допустимый транспорт для указанного заказа."
            )

        def sort_key(plan: ShipmentPlan) -> tuple[int, int, str]:
            priority_rank = 0 if plan.transport.transport_type == preferred_transport else 1
            return plan.units_required, priority_rank, plan.transport.name

        ordered_candidates = tuple(sorted(candidates, key=sort_key))
        return PlanningResult(
            order=order,
            selected=ordered_candidates[0],
            alternatives=ordered_candidates,
        )

    def _build_candidate(self, order: OrderLine, rule: LoadingRule) -> ShipmentPlan | None:
        transport = self._transport_catalog.get(rule.transport_type)
        if transport is None:
            return None

        if order.spec.length_m > transport.useful_length_m:
            return None

        pipe_outer_diameter_m = order.spec.diameter_mm / 1000
        if pipe_outer_diameter_m > transport.useful_width_m:
            return None
        if pipe_outer_diameter_m > transport.useful_height_m:
            return None

        capacity_per_unit = min(
            rule.max_pipes,
            self._payload_limited_capacity(order=order, rule=rule, transport=transport),
        )

        if capacity_per_unit <= 0:
            return None

        units_required = math.ceil(order.quantity / capacity_per_unit)
        full_units = order.quantity // capacity_per_unit
        remainder = order.quantity % capacity_per_unit
        last_unit_pipes = remainder if remainder != 0 else capacity_per_unit

        return ShipmentPlan(
            transport=transport,
            capacity_per_unit=capacity_per_unit,
            units_required=units_required,
            total_pipes=order.quantity,
            full_units=full_units,
            last_unit_pipes=last_unit_pipes,
        )

    @staticmethod
    def _payload_limited_capacity(
        order: OrderLine,
        rule: LoadingRule,
        transport: Transport,
    ) -> int:
        if transport.payload_t is None:
            return rule.max_pipes

        weight_per_pipe_t = (
            order.spec.unit_weight_t
            if order.spec.unit_weight_t is not None
            else rule.conservative_weight_per_pipe_t
        )
        return max(0, math.floor(transport.payload_t / weight_per_pipe_t))


def parse_range(value: str) -> tuple[float, float]:
    """Преобразование строки вида '46,0-50,0' или '34,0' в пару чисел."""

    normalized = value.replace(" ", "").replace(",", ".")
    if "-" in normalized:
        left, right = normalized.split("-", maxsplit=1)
        return float(left), float(right)
    number = float(normalized)
    return number, number


def build_rule(
    transport_type: TransportType,
    diameter_mm: int,
    wall_thickness_mm: int,
    weight_range: str,
    pipe_length_m: float,
    pipes_range: str,
) -> LoadingRule:
    min_weight_t, max_weight_t = parse_range(weight_range)
    min_pipes_f, max_pipes_f = parse_range(pipes_range)

    rule = LoadingRule(
        transport_type=transport_type,
        diameter_mm=diameter_mm,
        wall_thickness_mm=wall_thickness_mm,
        min_total_weight_t=min_weight_t,
        max_total_weight_t=max_weight_t,
        pipe_length_m=pipe_length_m,
        min_pipes=int(min_pipes_f),
        max_pipes=int(max_pipes_f),
    )
    OrderValidator.validate_rule(rule)
    return rule


def build_reference_rules() -> list[LoadingRule]:
    """Справочные нормы, перенесенные из задания."""

    wagon_rows = [
        (273, 6, "46,0-50,0", 11, "103-110"),
        (273, 8, "49,0-56,0", 11, "103-110"),
        (325, 6, "38,0-40,0", 11, "70-72"),
        (325, 7, "42,0-47,0", 11, "70-72"),
        (325, 10, "40,0-42,0", 11, "44-48"),
        (377, 9, "40,0-45,0", 11, "52-54"),
        (426, 7, "32,5-33,5", 11, "40"),
        (426, 8, "36,5-38,5", 11, "40"),
        (426, 10, "34,0", 11, "40"),
        (530, 8, "33,5-38,5", 11, "29-35"),
        (630, 8, "27,5-29,5", 11, "21"),
        (630, 9, "32,0-33,0", 11, "21"),
        (720, 8, "20,0-25,0", 11, "13-16"),
        (820, 8, "19,5-20,5", 11, "11"),
        (820, 9, "22,0-23,0", 11, "11"),
        (920, 8, "17,2-19,5", 11, "16"),
        (1020, 10, "15,0", 11, "6"),
        (1020, 12, "15,5-16,5", 11, "6"),
        (1020, 14, "20,0-23,0", 11, "5"),
    ]

    truck_rows = [
        (426, 7, "32,5-33,5", 11, "19"),
        (426, 8, "36,5-38,5", 11, "19"),
        (426, 10, "34,0", 11, "19"),
        (530, 8, "33,5-38,5", 11, "16"),
        (630, 8, "27,5-29,5", 11, "11"),
        (630, 9, "32,0-33,0", 11, "11"),
        (720, 8, "20,0-25,0", 11, "8-9"),
        (820, 8, "19,5-20,5", 11, "8"),
        (820, 9, "22,0-23,0", 11, "8"),
        (920, 8, "17,2-19,5", 11, "5"),
        (1020, 10, "15,0", 11, "4"),
        (1020, 12, "15,5-16,5", 11, "4"),
        (1420, 14, "20,0-23,0", 11, "2"),
    ]

    rules: list[LoadingRule] = []
    for row in wagon_rows:
        rules.append(build_rule(TransportType.WAGON, *row))
    for row in truck_rows:
        rules.append(build_rule(TransportType.TRUCK, *row))
    return rules


def build_transport_catalog() -> dict[TransportType, Transport]:
    """Базовый справочник транспорта из условия."""

    wagon = Transport(
        transport_type=TransportType.WAGON,
        name="ЖД вагон",
        useful_width_m=2 + 878 / 100, # Метры + см
        useful_height_m=2 + 60 / 100, # Метры + см
        useful_length_m=12 + 118 / 100, # Метры + см
        payload_t=None,
    )
    truck = Transport(
        transport_type=TransportType.TRUCK,
        name="Еврофура",
        useful_width_m=2.45,
        useful_height_m=2.40,
        useful_length_m=13.6,
        payload_t=40.0,
    )
    OrderValidator.validate_transport(wagon)
    OrderValidator.validate_transport(truck)
    return {
        TransportType.WAGON: wagon,
        TransportType.TRUCK: truck,
    }


def build_planner() -> TransportPlanner:
    repository = InMemoryLoadingRuleRepository(build_reference_rules())
    transport_catalog = build_transport_catalog()
    return TransportPlanner(repository=repository, transport_catalog=transport_catalog)


def format_result(result: PlanningResult) -> str:
    order = result.order
    selected = result.selected

    lines = [
        "Результат расчета",
        f"Сортамент: {order.spec.diameter_mm}x{order.spec.wall_thickness_mm}, длина {order.spec.length_m} м",
        f"Количество труб: {order.quantity}",
    ]

    if order.spec.unit_weight_t is not None:
        lines.append(f"Вес одной трубы: {order.spec.unit_weight_t} т")
    else:
        lines.append("Вес одной трубы: не задан, используется безопасная оценка из справочника")

    lines.extend(
        [
            f"Выбранный транспорт: {selected.transport.name}",
            f"Нужно единиц транспорта: {selected.units_required}",
            f"Вместимость одной единицы: до {selected.capacity_per_unit} шт.",
            f"Полностью загруженных единиц: {selected.full_units}",
            f"Загрузка последней единицы: {selected.last_unit_pipes} шт.",
            "Альтернативы:",
        ]
    )

    for plan in result.alternatives:
        lines.append(
            f"  - {plan.transport.name}: {plan.units_required} ед., вместимость {plan.capacity_per_unit} шт./ед."
        )

    return "\n".join(lines)


def print_transport_catalog(transport_catalog: dict[TransportType, Transport]) -> None:
    print("Справочник транспорта")
    for transport in transport_catalog.values():
        payload_text = (
            "не ограничена в модели"
            if transport.payload_t is None
            else f"{transport.payload_t} т"
        )
        print(
            f"- {transport.name}: ширина {transport.useful_width_m} м, "
            f"высота {transport.useful_height_m} м, длина {transport.useful_length_m} м, "
            f"грузоподъемность {payload_text}"
        )


def print_loading_rules(repository: LoadingRuleRepository) -> None:
    print("Справочные нормы загрузки")
    for rule in repository.list_all():
        print(
            f"- {rule.transport_type.display_name}: {rule.diameter_mm}x{rule.wall_thickness_mm}, "
            f"длина {rule.pipe_length_m} м, вес {rule.min_total_weight_t}-{rule.max_total_weight_t} т, "
            f"труб {rule.min_pipes}-{rule.max_pipes}"
        )


def _read_required_text(prompt: str) -> str:
    value = input(prompt).strip()
    if not value:
        raise ValidationError("Поле не должно быть пустым.")
    return value


def _read_int(prompt: str) -> int:
    raw_value = _read_required_text(prompt)
    try:
        return int(raw_value)
    except ValueError as error:
        raise ValidationError("Нужно ввести целое число.") from error


def _read_float(prompt: str) -> float:
    raw_value = _read_required_text(prompt).replace(",", ".")
    try:
        return float(raw_value)
    except ValueError as error:
        raise ValidationError("Нужно ввести число.") from error


def _read_optional_float(prompt: str) -> float | None:
    raw_value = input(prompt).strip()
    if not raw_value:
        return None
    normalized = raw_value.replace(",", ".")
    try:
        return float(normalized)
    except ValueError as error:
        raise ValidationError("Нужно ввести число или оставить поле пустым.") from error


def _read_transport_type(prompt: str) -> TransportType:
    raw_value = _read_required_text(prompt)
    return TransportType.from_user_value(raw_value)


def input_order() -> tuple[OrderLine, TransportType]:
    print("Введите данные заказа")
    diameter_mm = _read_int("Диаметр трубы, мм: ")
    wall_thickness_mm = _read_int("Толщина стенки, мм: ")
    length_m = _read_float("Длина трубы, м: ")
    unit_weight_t = _read_optional_float(
        "Вес одной трубы, т (можно оставить пустым): "
    )
    quantity = _read_int("Количество труб: ")
    preferred_transport = _read_transport_type(
        "Приоритетный транспорт (wagon/truck, вагон/машина): "
    )

    order = OrderLine(
        spec=PipeSpec(
            diameter_mm=diameter_mm,
            wall_thickness_mm=wall_thickness_mm,
            length_m=length_m,
            unit_weight_t=unit_weight_t,
        ),
        quantity=quantity,
    )
    OrderValidator.validate_order(order)
    return order, preferred_transport


def input_transport() -> Transport:
    print("Введите или обновите данные транспорта")
    transport_type = _read_transport_type(
        "Вид транспорта (wagon/truck, вагон/машина): "
    )
    name = _read_required_text("Название транспорта: ")
    useful_width_m = _read_float("Полезная ширина, м: ")
    useful_height_m = _read_float("Полезная высота, м: ")
    useful_length_m = _read_float("Полезная длина, м: ")
    payload_t = _read_optional_float(
        "Грузоподъемность, т (для вагона можно оставить пустым): "
    )

    transport = Transport(
        transport_type=transport_type,
        name=name,
        useful_width_m=useful_width_m,
        useful_height_m=useful_height_m,
        useful_length_m=useful_length_m,
        payload_t=payload_t,
    )
    OrderValidator.validate_transport(transport)
    return transport


def input_loading_rule() -> LoadingRule:
    print("Введите или обновите справочную норму загрузки")
    transport_type = _read_transport_type(
        "Вид транспорта (wagon/truck, вагон/машина): "
    )
    diameter_mm = _read_int("Диаметр трубы, мм: ")
    wall_thickness_mm = _read_int("Толщина стенки, мм: ")
    pipe_length_m = _read_float("Длина трубы, м: ")
    min_total_weight_t = _read_float("Минимальный общий вес загрузки, т: ")
    max_total_weight_t = _read_float("Максимальный общий вес загрузки, т: ")
    min_pipes = _read_int("Минимальное количество труб: ")
    max_pipes = _read_int("Максимальное количество труб: ")

    rule = LoadingRule(
        transport_type=transport_type,
        diameter_mm=diameter_mm,
        wall_thickness_mm=wall_thickness_mm,
        min_total_weight_t=min_total_weight_t,
        max_total_weight_t=max_total_weight_t,
        pipe_length_m=pipe_length_m,
        min_pipes=min_pipes,
        max_pipes=max_pipes,
    )
    OrderValidator.validate_rule(rule)
    return rule


def run_self_checks() -> None:
    planner = build_planner()

    result = planner.plan(
        order=OrderLine(spec=PipeSpec(426, 8, 11), quantity=80),
        preferred_transport=TransportType.TRUCK,
    )
    assert result.selected.transport.transport_type == TransportType.WAGON
    assert result.selected.units_required == 2

    result = planner.plan(
        order=OrderLine(spec=PipeSpec(273, 6, 11), quantity=150),
        preferred_transport=TransportType.TRUCK,
    )
    assert result.selected.transport.transport_type == TransportType.WAGON
    assert result.selected.units_required == 2

    result = planner.plan(
        order=OrderLine(spec=PipeSpec(1420, 14, 11), quantity=3),
        preferred_transport=TransportType.WAGON,
    )
    assert result.selected.transport.transport_type == TransportType.TRUCK
    assert result.selected.units_required == 2

    result = planner.plan(
        order=OrderLine(spec=PipeSpec(426, 8, 11, unit_weight_t=2.0), quantity=40),
        preferred_transport=TransportType.WAGON,
    )
    assert result.selected.transport.transport_type == TransportType.WAGON
    assert result.selected.units_required == 1

    try:
        planner.plan(
            order=OrderLine(spec=PipeSpec(500, 5, 11), quantity=10),
            preferred_transport=TransportType.TRUCK,
        )
    except ReferenceDataNotFoundError:
        pass
    else:
        raise AssertionError("Ожидалась ошибка ReferenceDataNotFoundError.")

    try:
        planner.plan(
            order=OrderLine(spec=PipeSpec(426, 8, 11), quantity=0),
            preferred_transport=TransportType.TRUCK,
        )
    except ValidationError:
        pass
    else:
        raise AssertionError("Ожидалась ошибка ValidationError.")


def run_demo() -> None:
    planner = build_planner()

    demo_cases = [
        (
            "Корректный пример 1",
            OrderLine(spec=PipeSpec(426, 8, 11), quantity=80),
            TransportType.TRUCK,
        ),
        (
            "Корректный пример 2",
            OrderLine(spec=PipeSpec(273, 6, 11), quantity=150),
            TransportType.TRUCK,
        ),
        (
            "Корректный пример 3",
            OrderLine(spec=PipeSpec(1420, 14, 11), quantity=3),
            TransportType.WAGON,
        ),
        (
            "Корректный пример 4 с весом одной трубы",
            OrderLine(spec=PipeSpec(426, 8, 11, unit_weight_t=2.0), quantity=40),
            TransportType.WAGON,
        ),
        (
            "Ошибочный пример 1: неизвестный сортамент",
            OrderLine(spec=PipeSpec(500, 5, 11), quantity=10),
            TransportType.TRUCK,
        ),
        (
            "Ошибочный пример 2: некорректное количество",
            OrderLine(spec=PipeSpec(426, 8, 11), quantity=0),
            TransportType.TRUCK,
        ),
    ]

    for title, order, preferred_transport in demo_cases:
        print(title)
        try:
            result = planner.plan(order=order, preferred_transport=preferred_transport)
            print(format_result(result))
        except PlanningError as error:
            print(f"Ошибка: {error}")
        print()


def run_interactive_console() -> None:
    repository = InMemoryLoadingRuleRepository(build_reference_rules())
    transport_catalog = build_transport_catalog()
    planner = TransportPlanner(repository=repository, transport_catalog=transport_catalog)

    actions = {
        "1": "Рассчитать отгрузку",
        "2": "Показать справочник транспорта",
        "3": "Добавить или обновить транспорт",
        "4": "Показать справочные нормы загрузки",
        "5": "Добавить или обновить норму загрузки",
        "6": "Запустить автопроверки",
        "7": "Показать демонстрацию на тестовых данных",
        "0": "Выход",
    }

    while True:
        print("Меню")
        for code, title in actions.items():
            print(f"{code}. {title}")

        choice = input("Выберите действие: ").strip()
        print()

        try:
            if choice == "1":
                order, preferred_transport = input_order()
                result = planner.plan(order=order, preferred_transport=preferred_transport)
                print(format_result(result))
            elif choice == "2":
                print_transport_catalog(transport_catalog)
            elif choice == "3":
                transport = input_transport()
                transport_catalog[transport.transport_type] = transport
                print("Транспорт сохранен.")
            elif choice == "4":
                print_loading_rules(repository)
            elif choice == "5":
                rule = input_loading_rule()
                repository.upsert(rule)
                print("Норма загрузки сохранена.")
            elif choice == "6":
                run_self_checks()
                print("Автопроверки выполнены успешно.")
            elif choice == "7":
                run_demo()
            elif choice == "0":
                print("Работа программы завершена.")
                break
            else:
                print("Неизвестная команда. Попробуйте еще раз.")
        except PlanningError as error:
            print(f"Ошибка: {error}")

        print()


if __name__ == "__main__":
    run_self_checks()
    run_demo()
    run_interactive_console()
