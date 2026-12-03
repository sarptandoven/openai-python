from typing import List, Generic, TypeVar

from pydantic import BaseModel

T = TypeVar("T")


class Item(BaseModel):
    title: str


class Page(BaseModel, Generic[T]):
    items: List[T]


class Envelope(BaseModel, Generic[T]):
    value: T
