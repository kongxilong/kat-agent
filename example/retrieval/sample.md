# 缓存系统设计与故障处理

## 缓存穿透
缓存穿透是指查询一个根本不存在的数据，缓存层和存储层都不会命中，导致每次请求都打到数据库。
常见解决方案有两种：一是布隆过滤器在缓存层之前拦截非法 key；二是将空结果也短暂缓存，并设置较短的过期时间。

## 缓存击穿
缓存击穿发生在某个热点 key 过期的瞬间，大量并发请求同时发现缓存失效，全部涌向后端数据库。
可以使用互斥锁重建缓存，或对热点 key 设置逻辑过期时间，由后台线程异步刷新。

## 缓存雪崩
缓存雪崩是指大量 key 在同一时间集中过期，或者缓存服务整体宕机，造成数据库瞬时压力骤增。
应对方式包括给过期时间加随机抖动、构建多级缓存、以及服务熔断降级。

## Redis persistence
Redis offers RDB snapshots and AOF append-only logs for durability.
RDB is compact and fast to restore, while AOF provides better data safety with every write logged.
