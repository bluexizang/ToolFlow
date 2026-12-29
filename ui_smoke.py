"""用两个本机浏览器页面演练跨窗口改价、确认失效、补款和客服接管。"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import expect, sync_playwright

from toolflow import AfterSalesEngine, Store
from toolflow.drafter import DrafterConfig
from toolflow.lab.scenarios import SCENARIOS
from toolflow.seed import seed_demo_data
from toolflow.web import WorkbenchServer


def verify_workbench(folder: Path) -> None:
    """验证页面交互并保存演示截图。

    Parameters
    ----------
    folder : Path
        仅保存截图。临时数据库和 HTTP 服务随测试退出而清理。
    """
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="tf-ui") as tmp:
        store = Store(Path(tmp) / "app.sqlite3")
        engine = AfterSalesEngine(store)
        seed_demo_data(store, engine)
        server = WorkbenchServer("127.0.0.1", 0, engine, drafter_config=DrafterConfig())
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        errors: list[str] = []

        def page_error(exc: PlaywrightError) -> None:
            errors.append(str(exc))
            print("error", str(exc))

        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(headless=True)
                ctx = browser.new_context(
                    viewport={"width": 1440, "height": 930},
                    locale="zh-CN",
                    timezone_id="Asia/Shanghai",
                )
                desk = ctx.new_page()
                lab = ctx.new_page()
                for page in [desk, lab]:
                    page.set_default_timeout(12000)
                    page.on("pageerror", page_error)
                desk.goto(base)
                lab.goto(base + "/lab")
                desk.locator(".ticket-item.active").wait_for()
                desk.locator("#btnDraft").click()
                expect(desk.locator("#btnApprove")).to_be_visible()
                expect(desk.locator("#rightPane")).to_contain_text("青轴 白色无背光")
                expect(desk.locator("#toast")).to_be_hidden(timeout=10000)
                desk.screenshot(path=folder / "desk.png", full_page=True)
                lab.locator("#runAll").click()
                expect(lab.locator("#status")).to_contain_text(
                    f"{len(SCENARIOS)} / {len(SCENARIOS)}", timeout=45000
                )
                lab.locator('[data-case="price"]').click()
                expect(lab.locator("#result")).to_contain_text("数据库核对结果")
                lab.screenshot(path=folder / "races.png", full_page=True)
                lab.locator('[data-case="missing"]').click()
                expect(lab.locator("#result")).to_contain_text("余额与流水不符")
                lab.screenshot(path=folder / "detected.png", full_page=True)
                lab.locator("[data-tab=load]").click()
                lab.locator("#requests").fill("10")
                lab.locator("#stock").fill("4")
                lab.locator("#runLoad").click()
                expect(lab.locator("#report h2")).to_have_text(
                    "核对通过", timeout=45000
                )
                desk.locator("[data-id=TK-1003]").click()
                expect(desk.locator("#midTitle")).to_contain_text("TK-1003")
                with ctx.expect_page() as chat_page:
                    desk.locator("#btnChat").click()
                chat = chat_page.value
                chat.on("pageerror", page_error)
                chat.set_viewport_size({"width": 375, "height": 812})
                expect(chat.locator("#order")).to_contain_text("ORD-20261203")
                chat.locator("#content").fill("只把护眼台灯换成深空灰")
                chat.locator("#send").click()
                expect(chat.locator("#thread")).to_contain_text("¥20.00")
                expect(chat.locator("#settlement")).to_contain_text("¥20.00")
                assert (
                    chat.evaluate(
                        "document.documentElement.scrollWidth-window.innerWidth"
                    )
                    == 0
                )
                chat.screenshot(path=folder / "chat-quote.png", full_page=True)
                desk.locator("#btnRefresh").click()
                expect(desk.locator("#messagePane")).to_contain_text("客服 · 已发送")
                lab.locator("[data-tab=catalog]").click()
                lab.locator("#chooser").select_option("SKU-LMP-GRY")
                lab.locator("#price").fill("299")
                lab.locator("#apply").click()
                expect(lab.locator("#notice")).to_contain_text("已提交")
                desk.locator("#btnApprove").click()
                expect(desk.locator(".money-card.charge b")).to_have_text("¥40.00")
                assert not engine.list_ledger()
                chat.reload()
                expect(chat.locator("#thread")).to_contain_text("¥40.00")
                desk.locator("#btnApprove").click()
                expect(desk.locator("#pay")).to_be_visible()
                assert engine.dashboard()["awaiting_payment"] == 1
                expect(desk.locator("#toast")).to_be_hidden(timeout=10000)
                desk.screenshot(path=folder / "hold.png", full_page=True)
                desk.locator("#pay").click()
                expect(desk.locator("#kResolved")).to_have_text("1")
                assert engine.dashboard()["awaiting_payment"] == 0
                chat.reload()
                expect(chat.locator("#thread")).to_contain_text("换货已完成")
                expect(chat.locator("#send")).to_be_disabled()
                expect(chat.locator("#settlement")).to_be_hidden()
                chat.screenshot(path=folder / "chat-paid.png", full_page=True)
                chat.close()
                lab.locator("#reload").click()
                expect(lab.locator("#movements")).to_contain_text("预留")
                lab.locator("summary").last.click()
                values = {
                    "sku_id": "SKU-LMP-TEST",
                    "product_id": "SKU-LMP",
                    "product_name": "护眼台灯 Pro",
                    "variant_label": "黄色测试款",
                    "price": "270.00",
                    "available_qty": "5",
                }
                for name, value in values.items():
                    lab.locator('[name="' + name + '"]').fill(value)
                lab.locator("#create button").click()
                expect(lab.locator("#notice")).to_contain_text("新规格")
                lab.locator("#delta").fill("-1")
                lab.locator("#apply").click()
                expect(lab.locator("#movements")).to_contain_text("模拟抢购")
                lab.locator("#makeSample summary").click()
                lab.locator("#sample [name=customer_message]").fill("请帮我退货退款")
                lab.locator("#makeTicket").click()
                expect(lab.locator("#openTicket")).to_be_visible()
                with ctx.expect_page() as new_page:
                    lab.locator("#openTicket").click()
                sample = new_page.value
                sample.on("pageerror", page_error)
                expect(sample.locator("#midTitle")).to_contain_text("模拟售后")
                sample.locator("#btnDraft").click()
                expect(sample.locator(".money-card.refund b")).to_have_text("¥270.00")
                assert (
                    next(
                        row
                        for row in engine.list_skus()
                        if row["sku_id"] == "SKU-LMP-TEST"
                    )["available_qty"]
                    == 4
                )
                sample.close()
                lab.screenshot(path=folder / "inventory.png", full_page=True)
                desk.locator("[data-id=TK-1002]").click()
                expect(desk.locator("#midTitle")).to_contain_text("TK-1002")
                desk.locator("#btnOwner").click()
                expect(desk.locator("#btnOwner")).to_have_text("交还助手")
                expect(desk.locator("#btnDraft")).to_be_disabled()
                desk.locator("#btnOwner").click()
                expect(desk.locator("#btnOwner")).to_have_text("人工接管")
                desk.locator("#msgInput").fill("请问什么时候发货？")
                desk.locator("#btnSendMsg").click()
                expect(desk.locator("#messagePane")).to_contain_text("请问什么时候发货")
                desk.locator("#btnDraft").click()
                expect(desk.locator("#messagePane")).to_contain_text("建议回复")
                expect(desk.locator("#btnApprove")).to_have_count(0)
                desk.locator("#draftAction").select_option("cancel_order")
                desk.locator("#btnSaveProposal").click()
                expect(desk.locator("#btnApprove")).to_be_visible()
                desk.locator("#ship").click()
                expect(desk.locator("#versionBadge")).to_contain_text("已发货")
                desk.locator("#btnApprove").click()
                expect(desk.locator("#messagePane")).to_contain_text("未执行旧方案")
                expect(desk.locator("#toast")).to_be_hidden(timeout=10000)
                for width in [375, 768, 1121, 1280]:
                    for label, page in [("desk", desk), ("inventory", lab)]:
                        page.set_viewport_size({"width": width, "height": 860})
                        overflow = page.evaluate(
                            "document.documentElement.scrollWidth-window.innerWidth"
                        )
                        if width == 375 or (overflow and width != 768):
                            page.screenshot(
                                path=folder / f"{label}_{width}.png", full_page=True
                            )
                        assert overflow == 0, (label, width, overflow)
                        print(label, width, "overflow", overflow)
                assert not errors, errors
                print("UI verified", engine.dashboard())
                browser.close()
        finally:
            server.shutdown()
            thread.join(timeout=5)
            server.server_close()


if __name__ == "__main__":
    verify_workbench(Path("outputs/toolflow_lab"))
