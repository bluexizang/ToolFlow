"""将用户的换货范围修订归约为当前状态，保留每次变更的来源。"""

from __future__ import annotations

import re
from typing import Any


def compact(text: str) -> str:
    """规范空白、连字符和大小写，不推断商品编号。"""
    return re.sub(r"[\s_\-]+", "", text.casefold()).replace("’", "'")


VERB = r"(?:exchange|swap|replace|return|process|alter|change|include|add)"
ACTION = re.compile(
    rf"(?P<remove>(?:donot|don't|never|not)(?:{VERB}(?:or{VERB})*)?"
    r"|不要(?:再)?(?:换|更换|退|处理)?|暂时不(?:换|更换|退)|不再(?:换|更换|退)"
    r"|不(?:换|更换|改|动|退)|保留原|keeporiginal)"
    rf"|(?P<add>{VERB}|更换|换|退|加上|加回|也要|一起处理)"
)
EXCLUSIVE = re.compile(
    r"only(?:exchange|swap|replace|process|return|the)"
    r"|只(?:换|更换|退|处理)|仅(?:换|更换|退|处理)"
)
UNCERTAIN = re.compile(
    rf"(?:maybe|perhaps|possibly|might)(?:wantto)?{VERB}"
    r"|(?:考虑|也许|可能|是否)(?:要)?(?:换|更换|退)"
)


def reduce_exchange_turn(
    state: dict[str, Any], text: str, items: list[dict[str, Any]],
    aliases: dict[str, tuple[str, ...]], turn: int,
) -> None:
    """按子句顺序应用新增、撤回、范围替换和不确定事件。

    Parameters
    ----------
    state : dict[str, Any]
        当前订单的可序列化需求状态，原位更新。
    text : str
        真实用户消息，不接收模型推测。
    items : list[dict[str, Any]]
        已通过工具观察到的订单商品。
    aliases : dict[str, tuple[str, ...]]
        商品名称词汇表，不包含参考动作。
    turn : int
        用户消息来源轮次。
    """
    included, excluded = set(state["included"]), set(state["excluded"])
    uncertain = set(state["uncertain"])
    all_ids = {item["item_id"] for item in items}

    def apply(action: str, ids: set[str], evidence: str) -> None:
        nonlocal included, excluded, uncertain
        if action == "replace":
            included = set(ids)
            excluded = all_ids - ids
            uncertain.clear()
        elif action == "include":
            included.update(ids)
            excluded.difference_update(ids)
            uncertain.difference_update(ids)
        elif action == "remove":
            included.difference_update(ids)
            excluded.update(ids)
            uncertain.difference_update(ids)
        else:
            uncertain.update(ids)
        state["events"].append({
            "turn": turn, "action": action,
            "item_ids": sorted(ids), "evidence": evidence,
        })

    clauses = re.split(r"[。.!！;；,，\n]+|\bbut\b|但是|但", text,
                       flags=re.IGNORECASE)
    for clause in clauses:
        value = compact(clause)
        mentions: list[tuple[int, int, str]] = []
        for item in items:
            name = item["name"]
            terms = (name,) + aliases.get(compact(name), ())
            found = [match for term in terms if compact(term)
                     for match in re.finditer(re.escape(compact(term)), value)]
            if found:
                match = min(found, key=lambda m: (m.start(), -m.end()))
                mentions.append((match.start(), match.end(), item["item_id"]))
        if not mentions:
            continue
        mentions.sort()
        if UNCERTAIN.search(value):
            apply("uncertain", {entry[2] for entry in mentions}, clause)
            continue
        actions: list[tuple[str, str]] = []
        previous_end = 0
        inherited: str | None = None
        only = bool(EXCLUSIVE.search(value))
        for index, (start, end, item_id) in enumerate(mentions):
            prefix = value[previous_end:start]
            tokens = list(ACTION.finditer(prefix))
            if tokens:
                inherited = ("remove" if tokens[-1].lastgroup == "remove"
                             else "include")
            next_start = (mentions[index + 1][0]
                          if index + 1 < len(mentions) else len(value))
            suffix = value[end:next_start]
            if re.match(r"(?:暂时不换|不换|不改|不动|保留原样|不退)", suffix):
                action = "remove"
            elif re.match(r"(?:更换|换|退)", suffix):
                action = "include"
            elif re.search(r"(?:keep|leave)(?:the)?$", prefix) and re.match(
                r"(?:unchanged|asis|original)", suffix,
            ):
                action = "remove"
            else:
                action = inherited or ("include" if only else "mention")
            actions.append((action, item_id))
            previous_end = end
        selected = {item for action, item in actions if action == "include"}
        collective = re.search(r"(?:都|一起|全部)(暂时不|不)?(?:更换|换|退)$", value)
        if collective:
            action = "remove" if collective.group(1) else "include"
            actions = [(action, item) for _, item in actions]
            selected = {item for kind, item in actions if kind == "include"}
        if only and selected:
            apply("replace", selected, clause)
        for action, item_id in actions:
            if action != "mention":
                apply(action, {item_id}, clause)
    state.update(included=sorted(included), excluded=sorted(excluded),
                 uncertain=sorted(uncertain))
