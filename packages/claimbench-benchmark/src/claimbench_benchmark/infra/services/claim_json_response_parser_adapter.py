from __future__ import annotations

from claimbench_benchmark.application.ports.benchmark_port import ResponseParser
from claimbench_benchmark.domain.claim_response_parser import ParsedResponse, parse_model_response


class ClaimJsonResponseParser(ResponseParser):
    def parse(self, raw_text: str) -> ParsedResponse:
        return parse_model_response(raw_text)
