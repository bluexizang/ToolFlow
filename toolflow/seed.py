"""演示种子数据与批量 CSV/JSON 工单导入工具。"""

from __future__ import annotations

import csv
import io
import json
from typing import Any

from .agent import case_version
from .engine import AfterSalesEngine
from .models import Address, DraftProposal, ProposalItem, WorkbenchError
from .store import Database, utc_now


def seed_demo_data(store: Database, engine: AfterSalesEngine) -> bool:
    """若数据库为空，写入贴合真实电商售后的演示 SKU、订单与 6 张典型工单。"""
    now = utc_now()
    skus = [
        ("SKU-KB-RED", "机械键盘 87键", "红轴 白色无背光", 39_900, 18),
        ("SKU-KB-BLU", "机械键盘 87键", "青轴 白色无背光", 39_900, 12),
        ("SKU-KB-BRN", "机械键盘 87键", "茶轴 黑色RGB", 44_900, 2),
        ("SKU-BOT-BLK", "保温水瓶 500ml", "磨砂黑", 12_900, 24),
        ("SKU-BOT-SLV", "保温水瓶 500ml", "拉丝银", 11_900, 15),
        ("SKU-LMP-WHT", "护眼台灯 Pro", "极简白", 25_900, 9),
        ("SKU-LMP-GRY", "护眼台灯 Pro", "深空灰", 27_900, 2),
        ("SKU-HD-BLK", "降噪耳机 Ultra", "曜石黑", 89_900, 6),
    ]
    addr_a = Address(
        recipient="林致远",
        phone="13812345678",
        province="上海市",
        city="浦东新区",
        detail="张江高科科苑路 88 号",
    )
    addr_b = Address(
        recipient="周晴",
        phone="13987654321",
        province="浙江省",
        city="杭州市",
        detail="西湖区文三路 259 号",
    )
    addr_c = Address(
        recipient="陈明浩",
        phone="13700001122",
        province="广东省",
        city="深圳市",
        detail="南山区科技园南路 10 号",
    )
    addr_d = Address(
        recipient="王思语",
        phone="13655556677",
        province="北京市",
        city="海淀区",
        detail="中关村南大街 18 号",
    )

    orders = [
        (
            "ORD-20261201",
            "C-101",
            "林致远",
            "pending_shipment",
            12_900,
            addr_a,
            [("SKU-BOT-BLK", "保温水瓶 500ml", "磨砂黑", 1, 12_900)],
        ),
        (
            "ORD-20261202",
            "C-102",
            "周晴",
            "pending_shipment",
            25_900,
            addr_b,
            [("SKU-LMP-WHT", "护眼台灯 Pro", "极简白", 1, 25_900)],
        ),
        (
            "ORD-20261203",
            "C-103",
            "陈明浩",
            "delivered",
            38_800,
            addr_c,
            [
                ("SKU-BOT-BLK", "保温水瓶 500ml", "磨砂黑", 1, 12_900),
                ("SKU-LMP-WHT", "护眼台灯 Pro", "极简白", 1, 25_900),
            ],
        ),
        (
            "ORD-20261204",
            "C-104",
            "王思语",
            "delivered",
            79_800,
            addr_d,
            [("SKU-KB-RED", "机械键盘 87键", "红轴 白色无背光", 2, 39_900)],
        ),
        (
            "ORD-20261205",
            "C-101",
            "林致远",
            "delivered",
            89_900,
            addr_a,
            [("SKU-HD-BLK", "降噪耳机 Ultra", "曜石黑", 1, 89_900)],
        ),
        (
            "ORD-20261206",
            "C-105",
            "赵宇",
            "delivered",
            39_900,
            addr_b,
            [("SKU-KB-RED", "机械键盘 87键", "红轴 白色无背光", 1, 39_900)],
        ),
    ]

    with store.connect(write=True) as conn:
        conn.lock("seed", "demo")
        if conn.execute("SELECT COUNT(*) AS n FROM inventory_skus").fetchone()["n"] > 0:
            return False
        for sku_id, pname, vlabel, price, qty in skus:
            conn.execute(
                "INSERT INTO inventory_skus "
                "(sku_id, product_id, product_name, variant_label, unit_price_cents, "
                "available_qty, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (sku_id, sku_id.rsplit("-", 1)[0], pname, vlabel, price, qty, now),
            )
        for oid, cid, cname, status, paid, addr, items in orders:
            conn.execute(
                "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)",
                (
                    oid,
                    cid,
                    cname,
                    status,
                    paid,
                    json.dumps(addr.model_dump(), ensure_ascii=False),
                    now,
                    now,
                ),
            )
            for sku_id, pname, vlabel, qty, price in items:
                conn.execute(
                    "INSERT INTO order_items "
                    "(order_id, sku_id, product_name, variant_label, qty, returned_qty, unit_price_cents) "
                    "VALUES (?, ?, ?, ?, ?, 0, ?)",
                    (oid, sku_id, pname, vlabel, qty, price),
                )

    # 工单 1：L0 未发货改址
    t1 = engine.create_ticket(
        ticket_id="TK-1001",
        order_id="ORD-20261201",
        subject="未发货修改收货地址",
        customer_message="还没发货吧？帮我把地址改到上海市徐汇区漕河泾田林路 140 号，收件人林致远，电话 13812345678。",
    )
    engine.save_proposal(
        t1["ticket"]["ticket_id"],
        DraftProposal(
            based_on=case_version(t1),
            action="modify_address",
            new_address=Address(
                recipient="林致远",
                phone="13812345678",
                province="上海市",
                city="徐汇区",
                detail="漕河泾田林路 140 号",
            ),
            reason="买家发货前申请改址",
            evidence_quote="帮我把地址改到上海市徐汇区漕河泾田林路 140 号",
            source="manual",
        ),
        actor="seed",
    )

    # 工单 2：L0 小额未发货取消
    t2 = engine.create_ticket(
        ticket_id="TK-1002",
        order_id="ORD-20261202",
        subject="买重复了申请取消订单",
        customer_message="刚发现家里有一台了，这单还没发帮我取消全额退一下吧。",
    )
    engine.save_proposal(
        t2["ticket"]["ticket_id"],
        DraftProposal(
            based_on=case_version(t2),
            action="cancel_order",
            reason="买家重复下单申请取消",
            evidence_quote="这单还没发帮我取消全额退一下",
            source="manual",
        ),
        actor="seed",
    )

    # 工单 3：L2 更改换货范围，低库存需复核
    t3 = engine.create_ticket(
        ticket_id="TK-1003",
        order_id="ORD-20261203",
        subject="换货范围改口：只换台灯",
        customer_message="保温水瓶和护眼台灯我都想换个颜色。",
    )
    t3 = engine.add_message(
        t3["ticket"]["ticket_id"],
        "算了，水瓶我不换了，留着自己用；只把护眼台灯 Pro 换成深空灰吧，差价我补。",
        role="customer",
    )
    lamp_item = next(i for i in t3["order"]["items"] if i["sku_id"] == "SKU-LMP-WHT")
    engine.save_proposal(
        t3["ticket"]["ticket_id"],
        DraftProposal(
            based_on=case_version(t3),
            action="exchange_items",
            items=[
                ProposalItem(
                    order_item_id=lamp_item["id"], qty=1, new_sku_id="SKU-LMP-GRY"
                )
            ],
            reason="按客户最新消息仅更换台灯（目标 SKU 扣减后仅剩 1 件，自动升为 L2 低库存复核）",
            evidence_quote="水瓶我不换了……只把护眼台灯 Pro 换成深空灰吧",
            source="manual",
        ),
        actor="seed",
    )

    # 工单 4：L1 部分退货（2 件键盘只退 1 件）
    t4 = engine.create_ticket(
        ticket_id="TK-1004",
        order_id="ORD-20261204",
        subject="两把键盘退一把",
        customer_message="两把机械键盘留一把自用，另外一把没拆封申请退货退款。",
    )
    kb_item = t4["order"]["items"][0]
    engine.save_proposal(
        t4["ticket"]["ticket_id"],
        DraftProposal(
            based_on=case_version(t4),
            action="return_refund",
            items=[ProposalItem(order_item_id=kb_item["id"], qty=1)],
            reason="部分退货 1 件，剩余 1 件保留",
            evidence_quote="两把机械键盘留一把自用，另外一把没拆封申请退货退款",
            source="manual",
        ),
        actor="seed",
    )

    # 工单 5：L2 高额仅退款
    t5 = engine.create_ticket(
        ticket_id="TK-1005",
        order_id="ORD-20261205",
        subject="高额耳机申请仅退款",
        customer_message="外包装有点压痕，我不想寄回了，直接给我全额仅退款吧。",
    )
    hd_item = t5["order"]["items"][0]
    engine.save_proposal(
        t5["ticket"]["ticket_id"],
        DraftProposal(
            based_on=case_version(t5),
            action="return_refund",
            items=[ProposalItem(order_item_id=hd_item["id"], qty=1)],
            refund_only=True,
            reason="高额仅退款请求，系统强制拦截交主管复核",
            evidence_quote="不想寄回了，直接给我全额仅退款",
            source="manual",
        ),
        actor="seed",
    )

    # 工单 6：待生成草案的开放工单（测试手动或 AI 一键抽取）
    engine.create_ticket(
        ticket_id="TK-1006",
        order_id="ORD-20261206",
        subject="想把红轴键盘换成青轴",
        customer_message="红轴手感偏软，能帮我把机械键盘 87键 换成青轴白色无背光吗？",
    )
    return True


def import_tickets_csv(engine: AfterSalesEngine, csv_text: str) -> dict[str, Any]:
    """导入 CSV 售后工单，列：order_id,subject,customer_message（可选 ticket_id）。"""
    reader = csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff")))
    required = {"order_id", "subject", "customer_message"}
    if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
        raise WorkbenchError(
            "INVALID_CSV", f"CSV 必须包含列：{', '.join(sorted(required))}"
        )
    created: list[str] = []
    errors: list[dict[str, Any]] = []
    for line_no, row in enumerate(reader, start=2):
        try:
            detail = engine.create_ticket(
                order_id=(row.get("order_id") or "").strip(),
                subject=(row.get("subject") or "").strip() or "导入售后工单",
                customer_message=(row.get("customer_message") or "").strip(),
                ticket_id=(row.get("ticket_id") or "").strip() or None,
                actor="csv_import",
            )
            created.append(detail["ticket"]["ticket_id"])
        except Exception as error:
            errors.append({"line": line_no, "error": str(error)})
    return {"created_count": len(created), "created": created, "errors": errors}
